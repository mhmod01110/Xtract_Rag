"""
FIXED Chat controller - UNIFIED SEARCH (text + tables always).
Tables are ALWAYS in the search space, not conditionally.
"""
from typing import List, Optional, Tuple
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
    ImageSearchResult,
    RetrievedChunk,
    ExtractedTable
)
from app.utils.exceptions import ChatNotFoundError, ValidationError

logger = logging.getLogger(__name__)


class UnifiedSearchResult:
    """Unified result from text chunks and tables."""
    def __init__(
        self,
        content: str,
        score: float,
        source_type: str,  # "chunk" or "table"
        document_id: str,
        page_start: int,
        page_end: int,
        section_title: str = "",
        chunk_id: str = None,
        table_id: str = None,
        image_ids: List[str] = None,
        table_obj: ExtractedTable = None
    ):
        self.content = content
        self.score = score
        self.source_type = source_type
        self.document_id = document_id
        self.page_start = page_start
        self.page_end = page_end
        self.section_title = section_title
        self.chunk_id = chunk_id
        self.table_id = table_id
        self.image_ids = image_ids or []
        self.table_obj = table_obj


class ChatController:
    """Controller for chat with UNIFIED search (text + tables)."""
    
    def __init__(
        self,
        chat_repo: ChatRepository,
        indexer,
        llm_service,
        settings,
        document_repo
    ):
        self.chat_repo = chat_repo
        self.indexer = indexer
        self.llm = llm_service
        self.settings = settings
        self.document_repo = document_repo
    
    async def send_message(
        self,
        message: str,
        chat_id: Optional[str] = None,
        category_ids: Optional[List[str]] = None,
        image_paths: Optional[List[str]] = None,
        top_k: int = 5
    ) -> ChatResponse:
        """
        Send a message and get a response.
        
        UNIFIED SEARCH: Retrieves from BOTH text chunks AND tables.
        """
        # Validate
        if image_paths and len(image_paths) > self.settings.max_chat_images:
            raise ValidationError(
                f"Maximum {self.settings.max_chat_images} images allowed"
            )
        
        # Create/get chat session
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
        
        await self.chat_repo.add_message(chat_id, user_message)
        
        # Get context window
        context_messages = await self.chat_repo.get_recent_messages(
            chat_id,
            limit=self.settings.chat_context_window
        )
        
        # Initialize services
        self.indexer.initialize()
        self.llm.initialize()
        
        # ========================================
        # UNIFIED SEARCH: Text + Tables
        # ========================================
        unified_results = await self._unified_search(
            query=message,
            top_k=top_k,
            category_ids=category_ids
        )
        
        logger.info(f"Unified search returned {len(unified_results)} results")
        
        # Separate for processing
        text_chunks = []
        table_results = []
        
        for result in unified_results:
            if result.source_type == "chunk":
                # Convert to RetrievedChunk for compatibility
                chunk = RetrievedChunk(
                    chunk_id=result.chunk_id,
                    content=result.content,
                    score=result.score,
                    section_title=result.section_title,
                    page_start=result.page_start,
                    page_end=result.page_end,
                    images=[],
                    tables=[]
                )
                chunk.image_ids = result.image_ids  # Add for later use
                text_chunks.append(chunk)
            elif result.source_type == "table":
                table_results.append(result.table_obj)
        
        logger.info(f"  → {len(text_chunks)} text chunks, {len(table_results)} tables")
        
        # ========================================
        # SEARCH FOR IMAGES (always run)
        # ========================================
        image_results = []
        try:
            image_results = await self._search_images(
                message, image_paths, category_ids
            )
            logger.info(f"Found {len(image_results)} related images")
        except Exception as e:
            logger.warning(f"Image search failed: {e}")
        
        # Extract images from chunks too
        image_paths_from_chunks = []
        
        for chunk in text_chunks:
            if hasattr(chunk, 'image_ids') and chunk.image_ids:
                for img_id in chunk.image_ids:
                    try:
                        img = await self.document_repo.get_image_by_id(img_id)
                        if img and img.image_path and Path(img.image_path).exists():
                            image_paths_from_chunks.append(img.image_path)
                    except Exception as e:
                        logger.warning(f"Could not get image {img_id}: {e}")
        
        # Also add from image search results
        for img_result in image_results:
            if img_result.image_path and Path(img_result.image_path).exists():
                if img_result.image_path not in image_paths_from_chunks:
                    image_paths_from_chunks.append(img_result.image_path)
        
        logger.info(f"Total images for context: {len(image_paths_from_chunks)}")
        
        # ========================================
        # BUILD CHAT HISTORY
        # ========================================
        chat_history = self._build_chat_context(context_messages[:-1])
        
        # ========================================
        # GENERATE RESPONSE
        # ========================================
        try:
            enhanced_query = (
                f"Previous conversation:\n{chat_history}\n\nCurrent question: {message}"
                if chat_history else message
            )
            
            answer = await self.llm.generate_multimodal_response(
                query=enhanced_query,
                context_chunks=text_chunks,
                tables=table_results,  # Tables included!
                image_paths=image_paths_from_chunks,
                user_uploaded_images=image_paths,
                max_retrieved_images=3,
                max_user_images=5
            )
            
            logger.info("Generated response successfully")
            
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            answer = "I apologize, but I couldn't generate a response. Please try again."
        
        # ========================================
        # COLLECT SOURCES WITH METADATA
        # ========================================
        sources = await self._build_sources_with_metadata(
            unified_results,
            category_ids
        )
        
        # ========================================
        # CREATE ASSISTANT MESSAGE
        # ========================================
        assistant_message_id = f"msg_{uuid.uuid4().hex[:12]}"
        assistant_message = ChatMessage(
            message_id=assistant_message_id,
            role="assistant",
            content=answer,
            image_paths=[],
            sources=sources,
            timestamp=datetime.utcnow()
        )
        
        await self.chat_repo.add_message(chat_id, assistant_message)
        
        return ChatResponse(
            chat_id=chat_id,
            message_id=assistant_message_id,
            answer=answer,
            sources=sources,
            image_results=image_results
        )
    
    async def _unified_search(
        self,
        query: str,
        top_k: int,
        category_ids: Optional[List[str]] = None
    ) -> List[UnifiedSearchResult]:
        """
        Unified search across text chunks AND tables.
        Returns combined results sorted by relevance.
        
        Strategy:
        1. Search text chunks (get top_k)
        2. Search tables (get top_k/2)
        3. Combine and re-rank by score
        4. Return top_k overall
        """
        all_results = []
        
        # ========================================
        # 1. Search TEXT CHUNKS
        # ========================================
        try:
            text_results = self.indexer.query(
                query_text=query,
                top_k=top_k,
                category_ids=category_ids
            )
            
            for chunk in text_results:
                all_results.append(UnifiedSearchResult(
                    content=chunk.content,
                    score=chunk.score,
                    source_type="chunk",
                    document_id=chunk.chunk_id.split("_chunk_")[0],
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section_title=chunk.section_title,
                    chunk_id=chunk.chunk_id,
                    image_ids=getattr(chunk, 'image_ids', [])
                ))
            
            logger.info(f"Text search: {len(text_results)} chunks")
            
        except Exception as e:
            logger.error(f"Text search failed: {e}")
        
        # ========================================
        # 2. Search TABLES (always!)
        # ========================================
        try:
            table_search_results = self.indexer.search_tables_by_text(
                query_text=query,
                top_k=max(3, top_k // 2),  # Get at least 3 tables
                category_ids=category_ids
            )
            
            # Fetch full table objects
            for table_result in table_search_results:
                table_id = table_result.get("table_id")
                doc_id = table_result.get("document_id")
                
                if table_id and doc_id:
                    # Get full table from DB
                    tables = await self.document_repo.get_tables_by_document(doc_id)
                    
                    for tbl in tables:
                        if tbl.table_id == table_id:
                            # Build content from table
                            table_content = f"[Table on page {tbl.page_number}]\n"
                            if tbl.section_title:
                                table_content += f"Section: {tbl.section_title}\n"
                            if tbl.markdown_content:
                                table_content += tbl.markdown_content[:1500]  # Limit size
                            
                            all_results.append(UnifiedSearchResult(
                                content=table_content,
                                score=table_result.get("score", 0.0),
                                source_type="table",
                                document_id=doc_id,
                                page_start=tbl.page_number,
                                page_end=tbl.page_number,
                                section_title=tbl.section_title or "",
                                table_id=table_id,
                                table_obj=tbl
                            ))
                            break
            
            logger.info(f"Table search: {len(table_search_results)} tables")
            
        except Exception as e:
            logger.error(f"Table search failed: {e}")
        
        # ========================================
        # 3. COMBINE AND RE-RANK
        # ========================================
        # Sort by score (highest first)
        all_results.sort(key=lambda x: x.score, reverse=True)
        
        # Return top_k
        return all_results[:top_k]
    
    async def _build_sources_with_metadata(
        self,
        unified_results: List[UnifiedSearchResult],
        category_ids: Optional[List[str]] = None
    ) -> dict:
        """
        Build sources dict with full metadata:
        - filename
        - category_name
        - pages (sorted by relevance)
        - score
        """
        sources_map = {}
        
        for result in unified_results:
            doc_id = result.document_id
            
            if doc_id not in sources_map:
                # Get document metadata
                try:
                    doc = await self.document_repo.get_by_id(doc_id)
                    
                    category_name = None
                    if doc and doc.category_id:
                        from app.core.dependencies import container
                        category = await container.category_repo.get_by_id(doc.category_id)
                        category_name = category.name if category else None
                    
                    sources_map[doc_id] = {
                        "document_id": doc_id,
                        "filename": doc.filename if doc else "Unknown",
                        "category_id": doc.category_id if doc else None,
                        "category_name": category_name,
                        "pages": {},  # page -> score mapping
                        "max_score": 0.0,
                        "source_types": set()  # Track if from chunk/table
                    }
                except Exception as e:
                    logger.warning(f"Could not get doc metadata for {doc_id}: {e}")
                    sources_map[doc_id] = {
                        "document_id": doc_id,
                        "filename": "Unknown",
                        "category_id": None,
                        "category_name": None,
                        "pages": {},
                        "max_score": 0.0,
                        "source_types": set()
                    }
            
            # Add pages with scores
            for page in range(result.page_start, result.page_end + 1):
                if page not in sources_map[doc_id]["pages"]:
                    sources_map[doc_id]["pages"][page] = result.score
                else:
                    # Keep highest score for this page
                    sources_map[doc_id]["pages"][page] = max(
                        sources_map[doc_id]["pages"][page],
                        result.score
                    )
            
            # Update max score
            sources_map[doc_id]["max_score"] = max(
                sources_map[doc_id]["max_score"],
                result.score
            )
            
            # Track source type
            sources_map[doc_id]["source_types"].add(result.source_type)
        
        # Sort sources by max_score
        sorted_sources = dict(sorted(
            sources_map.items(),
            key=lambda x: x[1]["max_score"],
            reverse=True
        ))
        
        # Format for response
        formatted_sources = {}
        for doc_id, data in sorted_sources.items():
            # Sort pages by score
            sorted_pages = sorted(
                data["pages"].keys(),
                key=lambda p: data["pages"][p],
                reverse=True
            )
            
            formatted_sources[doc_id] = {
                "filename": data["filename"],
                "category_id": data["category_id"],
                "category_name": data["category_name"],
                "pages": sorted_pages,
                "score": data["max_score"],
                "contains": list(data["source_types"])  # ["chunk", "table"]
            }
        
        return formatted_sources
    
    async def _search_images(
        self,
        message: str,
        image_paths: Optional[List[str]],
        category_ids: Optional[List[str]]
    ) -> List[ImageSearchResult]:
        """Search for related images (always runs)."""
        if image_paths:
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
        """Build context from chat history."""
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
        
        chat_dir = self.settings.chat_images_dir / chat_id
        if chat_dir.exists():
            import shutil
            shutil.rmtree(chat_dir)
            logger.info(f"Deleted chat images: {chat_dir}")
        
        return await self.chat_repo.delete(chat_id)
    
    async def save_uploaded_images(
        self,
        images: list,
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