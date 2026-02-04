"""
Chat controller with business logic.
"""
from typing import List, Optional
from pathlib import Path
import logging
import uuid
import base64
from datetime import datetime

from app.repositories import ChatRepository
from app.schemas import (
    ChatMessage,
    ChatSession,
    ChatResponse,
    ImageSearchResult
)
from app.utils.exceptions import ChatNotFoundError, ValidationError

logger = logging.getLogger(__name__)


class ChatController:
    """Controller for chat operations."""
    
    def __init__(
        self,
        chat_repo: ChatRepository,
        indexer,
        llm_service,
        settings
    ):
        self.chat_repo = chat_repo
        self.indexer = indexer
        self.llm = llm_service
        self.settings = settings
    
    async def send_message(
        self,
        message: str,
        chat_id: Optional[str] = None,
        category_ids: Optional[List[str]] = None,
        image_paths: Optional[List[str]] = None,
        top_k: int = 5
    ) -> ChatResponse:
        """Send a message and get a response."""
        # Validate image count
        if image_paths and len(image_paths) > self.settings.max_chat_images:
            raise ValidationError(
                f"Maximum {self.settings.max_chat_images} images allowed per message"
            )
        
        # Create or get chat session
        is_new_chat = chat_id is None
        if is_new_chat:
            chat_id = f"chat_{uuid.uuid4().hex[:12]}"
            await self.chat_repo.create(chat_id, category_ids)
        else:
            existing_chat = await self.chat_repo.get_by_id(chat_id)
            if not existing_chat:
                raise ChatNotFoundError(chat_id)
            if category_ids is None:
                category_ids = existing_chat.category_ids
        
        # Create user message
        user_message_id = f"msg_{uuid.uuid4().hex[:12]}"
        user_message = ChatMessage(
            message_id=user_message_id,
            role="user",
            content=message,
            image_paths=image_paths or [],
            timestamp=datetime.utcnow()
        )
        
        # Save user message (autosave)
        await self.chat_repo.add_message(chat_id, user_message)
        
        # Get context window
        context_messages = await self.chat_repo.get_recent_messages(
            chat_id,
            limit=self.settings.chat_context_window
        )
        
        # Initialize services
        self.indexer.initialize()
        self.llm.initialize()
        
        # Retrieve relevant chunks
        retrieved_chunks = self.indexer.query(
            query_text=message,
            top_k=top_k,
            category_ids=category_ids
        )
        
        # Search for related images
        image_results = []
        if image_paths or "image" in message.lower():
            try:
                image_results = await self._search_images(
                    message, image_paths, category_ids
                )
            except Exception as e:
                logger.warning(f"Image search failed: {e}")
        
        # Build chat context
        chat_history = self._build_chat_context(context_messages[:-1])
        
        # Generate response
        try:
            enhanced_query = (
                f"Previous conversation:\n{chat_history}\n\nCurrent question: {message}"
                if chat_history else message
            )
            answer = await self.llm.generate_response(
                query=enhanced_query,
                context_chunks=retrieved_chunks
            )
        except Exception as e:
            logger.warning(f"LLM generation failed: {e}")
            answer = "I apologize, but I couldn't generate a response. Please try again."
        
        # Collect sources with page numbers
        sources = {}
        if retrieved_chunks:
            for chunk in retrieved_chunks:
                doc_id = chunk.chunk_id.split("_chunk_")[0]
                if doc_id not in sources:
                    sources[doc_id] = []
                # Add pages from this chunk
                for page in range(chunk.page_start, chunk.page_end + 1):
                    if page not in sources[doc_id]:
                        sources[doc_id].append(page)
            
            # Sort pages for each document
            for doc_id in sources:
                sources[doc_id].sort()
        
        # Create assistant message
        assistant_message_id = f"msg_{uuid.uuid4().hex[:12]}"
        assistant_message = ChatMessage(
            message_id=assistant_message_id,
            role="assistant",
            content=answer,
            image_paths=[],
            sources=sources,  # Save sources to DB
            timestamp=datetime.utcnow()
        )
        
        # Save assistant message (autosave)
        await self.chat_repo.add_message(chat_id, assistant_message)
        
        return ChatResponse(
            chat_id=chat_id,
            message_id=assistant_message_id,
            answer=answer,
            sources=sources,
            image_results=image_results
        )
    
    async def _search_images(
        self,
        message: str,
        image_paths: Optional[List[str]],
        category_ids: Optional[List[str]]
    ) -> List[ImageSearchResult]:
        """Search for related images."""
        if image_paths:
            # Use first uploaded image for similarity search
            with open(image_paths[0], "rb") as f:
                image_data = base64.b64encode(f.read()).decode()
            raw_results = self.indexer.search_images_by_image(
                image_data=image_data,
                text=message,
                top_k=3,
                category_ids=category_ids
            )
        else:
            raw_results = self.indexer.search_images_by_text(
                query_text=message,
                top_k=3,
                category_ids=category_ids
            )
        
        return [
            ImageSearchResult(
                image_id=r.get("image_id", ""),
                document_id=r.get("document_id", ""),
                page_number=r.get("page_number", 0),
                section_title=r.get("section_title"),
                caption=r.get("caption"),
                image_path=r.get("image_path", ""),
                score=r.get("score", 0.0)
            )
            for r in raw_results
        ]
    
    def _build_chat_context(self, messages: List[ChatMessage]) -> str:
        """Build context string from chat history."""
        context_parts = []
        for msg in messages:
            role = "User" if msg.role == "user" else "Assistant"
            context_parts.append(f"{role}: {msg.content}")
            if msg.image_paths:
                context_parts.append(f"  [Attached {len(msg.image_paths)} image(s)]")
        return "\n".join(context_parts)
    
    async def get_chat(self, chat_id: str) -> ChatSession:
        """Get a chat session by ID."""
        chat = await self.chat_repo.get_by_id(chat_id)
        if not chat:
            raise ChatNotFoundError(chat_id)
        return chat
    
    async def list_chats(self, limit: int = 50) -> List[ChatSession]:
        """List all chat sessions."""
        return await self.chat_repo.get_all(limit=limit)
    
    async def delete_chat(self, chat_id: str) -> bool:
        """Delete a chat session and its images."""
        chat = await self.chat_repo.get_by_id(chat_id)
        if not chat:
            raise ChatNotFoundError(chat_id)
        
        # Delete chat images directory
        chat_dir = self.settings.chat_images_dir / chat_id
        if chat_dir.exists():
            import shutil
            shutil.rmtree(chat_dir)
            logger.info(f"Deleted chat images: {chat_dir}")
        
        return await self.chat_repo.delete(chat_id)
    
    async def save_uploaded_images(
        self,
        images: list,  # List of UploadFile
        chat_id: str
    ) -> List[str]:
        """Save uploaded images and return paths."""
        saved_paths = []
        chat_dir = self.settings.chat_images_dir / chat_id
        chat_dir.mkdir(parents=True, exist_ok=True)
        
        for img in images:
            if not img.filename:
                continue
            
            ext = Path(img.filename).suffix or ".jpg"
            filename = f"{uuid.uuid4().hex}{ext}"
            file_path = chat_dir / filename
            
            content = await img.read()
            with open(file_path, "wb") as f:
                f.write(content)
            
            saved_paths.append(str(file_path))
            logger.info(f"Saved chat image: {file_path}")
        
        return saved_paths
