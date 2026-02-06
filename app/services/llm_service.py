"""
FIXED LLM Service for GROQ API with proper multimodal support.
Images sent as vision API format, NOT as base64 text in context.
"""
from groq import Groq, AsyncGroq
from typing import List, Optional, Dict, Any
import logging
import base64
from pathlib import Path

from app.config.settings import get_settings
from app.schemas import Chunk, ExtractedImage, RetrievedChunk

logger = logging.getLogger(__name__)


class LLMService:
    """
    LLM service using GROQ API with Qwen models.
    Supports text generation and multimodal (vision) queries.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.client: Optional[AsyncGroq] = None
        self.text_model = self.settings.qwen_text_model
        self.vision_model = "llama-3.2-90b-vision-preview"  # GROQ's vision model
    
    def initialize(self) -> None:
        """Initialize the GROQ client."""
        if not self.settings.groq_api_key:
            logger.warning("GROQ API key not configured")
            return
        
        import os
        os.environ["GROQ_API_KEY"] = self.settings.groq_api_key
        
        self.client = AsyncGroq()
        logger.info(f"Initialized GROQ client (text: {self.text_model}, vision: {self.vision_model})")
    
    async def generate_response(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate a TEXT-ONLY response (no images).
        Use generate_multimodal_response() when images are involved.
        """
        if not self.client:
            raise ValueError("GROQ client not initialized. Check API key.")
        
        # Build context from chunks (TEXT ONLY)
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            # Mention if images exist but DON'T include base64
            image_note = ""
            if hasattr(chunk, 'image_ids') and chunk.image_ids:
                image_note = f" [Contains {len(chunk.image_ids)} image(s)]"
            
            context_parts.append(
                f"[Source {i} - {chunk.section_title} (Pages {chunk.page_start}-{chunk.page_end}){image_note}]\n"
                f"{chunk.content}\n"
            )
        
        context = "\n".join(context_parts)
        
        if system_prompt is None:
            system_prompt = """You are a helpful assistant that answers questions based on the provided context.
Use only the information from the context to answer questions.
If the context doesn't contain relevant information, say so.
Always cite your sources by mentioning the section title and page numbers."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user", 
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ]
        
        try:
            response = await self.client.chat.completions.create(
                model=self.text_model,
                messages=messages,
                temperature=0.7,
                max_tokens=2000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    async def generate_multimodal_response(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        tables: Optional[List[Any]] = None,  # Added tables argument
        image_paths: Optional[List[str]] = None,
        user_uploaded_images: Optional[List[str]] = None,
        max_retrieved_images: int = 3,
        max_user_images: int = 5
    ) -> str:
        """
        Generate response with PROPER multimodal handling.
        
        KEY POINTS:
        - Text context does NOT contain base64
        - Images sent separately as vision API objects
        - User images get priority and high detail
        - Retrieved images use low detail to save tokens
        
        Args:
            query: User question
            context_chunks: Text chunks (NO BASE64 INSIDE)
            tables: List of table objects to include in context
            image_paths: Paths to relevant images from retrieval
            user_uploaded_images: User's uploaded query images
            max_retrieved_images: Limit retrieved images (token management)
            max_user_images: Limit user images
            
        Returns:
            Generated response mentioning images when relevant
        """
        if not self.client:
            raise ValueError("GROQ client not initialized")
        
        # ==========================================
        # 1. Build TEXT-ONLY context
        # ==========================================
        context_parts = []
        image_metadata = []  # Track which chunks have images
        
        for i, chunk in enumerate(context_chunks, 1):
            image_mention = ""
            if hasattr(chunk, 'image_ids') and chunk.image_ids:
                image_mention = f" [Contains {len(chunk.image_ids)} image(s)]"
                image_metadata.append({
                    'source_num': i,
                    'section': chunk.section_title,
                    'page_range': f"{chunk.page_start}-{chunk.page_end}",
                    'num_images': len(chunk.image_ids)
                })
            
            context_parts.append(
                f"[Source {i} - {chunk.section_title} "
                f"(Pages {chunk.page_start}-{chunk.page_end})"
                f"{image_mention}]\n{chunk.content}\n"
            )
        
        # Add tables to context
        if tables:
            context_parts.append("\n=== RELEVANT TABLES ===\n")
            for i, table in enumerate(tables, 1):
                # Handle both dicts and objects (ExtractedTable)
                if hasattr(table, 'markdown_content'):
                    content = table.markdown_content
                    page = table.page_number
                    title = table.section_title
                else:
                    content = table.get('markdown', '') or str(table)
                    page = table.get('page_number', '?')
                    title = table.get('section_title', '')
                
                context_parts.append(
                    f"[Table {i} - Section: {title} (Page {page})]\n{content}\n"
                )
        
        context_text = "\n".join(context_parts)
        
        # ==========================================
        # 2. Prepare system prompt for multimodal
        # ==========================================
        system_content = """You are a helpful assistant that answers questions based on both text context and images.

IMPORTANT INSTRUCTIONS:
1. When images are provided, examine them carefully and reference them in your answer
2. Describe what you see in the images when relevant to the question
3. Cite sources by section title and page numbers
4. If an image directly answers the question, say so explicitly
5. Combine information from both text and images for comprehensive answers"""
        
        # ==========================================
        # 3. Build user message with text + images
        # ==========================================
        user_content = []
        
        # Add text context first
        user_content.append({
            "type": "text",
            "text": f"Context:\n{context_text}\n\nQuestion: {query}"
        })
        
        # ==========================================
        # 4. Add RETRIEVED images (low detail)
        # ==========================================
        if image_paths:
            logger.info(f"Adding {len(image_paths)} retrieved images to request")
            
            for idx, img_path in enumerate(image_paths[:max_retrieved_images]):
                try:
                    with open(img_path, "rb") as f:
                        img_b64 = base64.b64encode(f.read()).decode()
                    
                    # Determine format from extension
                    ext = Path(img_path).suffix.lower().replace('.', '')
                    if ext not in ['png', 'jpg', 'jpeg', 'gif', 'webp']:
                        ext = 'png'
                    
                    user_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{ext};base64,{img_b64}",
                            "detail": "low"  # Save tokens for retrieved images
                        }
                    })
                    logger.debug(f"Added retrieved image {idx+1}: {Path(img_path).name}")
                    
                except Exception as e:
                    logger.warning(f"Could not load retrieved image {img_path}: {e}")
        
        # ==========================================
        # 5. Add USER uploaded images (high detail)
        # ==========================================
        if user_uploaded_images:
            logger.info(f"Adding {len(user_uploaded_images)} user-uploaded images to request")
            
            for idx, img_path in enumerate(user_uploaded_images[:max_user_images]):
                try:
                    with open(img_path, "rb") as f:
                        img_b64 = base64.b64encode(f.read()).decode()
                    
                    ext = Path(img_path).suffix.lower().replace('.', '')
                    if ext not in ['png', 'jpg', 'jpeg', 'gif', 'webp']:
                        ext = 'png'
                    
                    user_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{ext};base64,{img_b64}",
                            "detail": "high"  # High detail for user images
                        }
                    })
                    logger.debug(f"Added user image {idx+1}: {Path(img_path).name}")
                    
                except Exception as e:
                    logger.warning(f"Could not load user image {img_path}: {e}")
        
        # ==========================================
        # 6. Build final messages
        # ==========================================
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]
        
        # ==========================================
        # 7. Try VISION model first
        # ==========================================
        if image_paths or user_uploaded_images:
            try:
                logger.info(f"Calling vision model: {self.vision_model}")
                
                response = await self.client.chat.completions.create(
                    model=self.vision_model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=2000
                )
                
                answer = response.choices[0].message.content
                logger.info("Vision model response generated successfully")
                return answer
                
            except Exception as e:
                logger.warning(f"Vision model failed: {e}")
                logger.info("Falling back to text-only model with image descriptions")
        
        # ==========================================
        # 8. FALLBACK: Text-only with descriptions
        # ==========================================
        try:
            # Build fallback context with image filenames
            fallback_parts = [context_text]
            
            if image_paths or user_uploaded_images:
                fallback_parts.append("\n\n=== RELEVANT IMAGES ===")
                
                if image_paths:
                    fallback_parts.append("Retrieved from document:")
                    for img_path in image_paths[:max_retrieved_images]:
                        fallback_parts.append(f"  • {Path(img_path).name}")
                
                if user_uploaded_images:
                    fallback_parts.append("\nUser uploaded:")
                    for img_path in user_uploaded_images[:max_user_images]:
                        fallback_parts.append(f"  • {Path(img_path).name}")
            
            fallback_context = "\n".join(fallback_parts)
            
            response = await self.client.chat.completions.create(
                model=self.text_model,
                messages=[
                    {
                        "role": "system",
                        "content": "Answer based on context. Mention that images are referenced but you cannot view them directly."
                    },
                    {
                        "role": "user",
                        "content": f"{fallback_context}\n\nQuestion: {query}"
                    }
                ],
                temperature=0.7,
                max_tokens=2000
            )
            
            answer = response.choices[0].message.content
            logger.info("Fallback text model response generated")
            return answer
            
        except Exception as fallback_error:
            logger.error(f"Fallback also failed: {fallback_error}")
            raise
    
    async def analyze_image(
        self,
        image: ExtractedImage,
        query: Optional[str] = None
    ) -> str:
        """
        Analyze a single image using vision model.
        
        Args:
            image: ExtractedImage object with path
            query: Optional specific question about the image
            
        Returns:
            Image analysis/description
        """
        if not self.client:
            raise ValueError("GROQ client not initialized")
        
        if not Path(image.image_path).exists():
            return f"Image not available: {image.image_path}"
        
        # Load image
        try:
            with open(image.image_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode()
        except Exception as e:
            return f"Could not load image: {e}"
        
        # Build prompt
        if query:
            prompt = f"Analyze this image and answer: {query}"
        else:
            prompt = "Describe this image in detail, including any text, charts, diagrams, or figures present."
        
        # Prepare messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{image.image_format};base64,{image_data}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ]
        
        try:
            response = await self.client.chat.completions.create(
                model=self.vision_model,
                messages=messages,
                temperature=0.5,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.warning(f"Vision analysis failed: {e}")
            if image.caption:
                return f"Image caption: {image.caption}"
            return f"Image on page {image.page_number} ({image.width}x{image.height} {image.image_format})"


# Global LLM service instance
llm_service = LLMService()


def get_llm_service() -> LLMService:
    """Dependency for getting LLM service."""
    return llm_service