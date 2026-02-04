"""
LLM Service for GROQ API with Qwen models.
Handles text generation and multimodal queries.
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
    Supports text generation and image analysis.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.client: Optional[AsyncGroq] = None
        self.text_model = self.settings.qwen_text_model
    
    def initialize(self) -> None:
        """Initialize the GROQ client."""
        if not self.settings.groq_api_key:
            logger.warning("GROQ API key not configured")
            return
        
        import os
        os.environ["GROQ_API_KEY"] = self.settings.groq_api_key
        
        # Initialize without passing api_key directly for compatibility
        self.client = AsyncGroq()
        logger.info(f"Initialized GROQ client with model: {self.text_model}")
    
    async def generate_response(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate a response using retrieved context.
        
        Args:
            query: User query
            context_chunks: Retrieved chunks for context
            system_prompt: Optional custom system prompt
            
        Returns:
            Generated response text
        """
        if not self.client:
            raise ValueError("GROQ client not initialized. Check API key.")
        
        # Build context from chunks
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            context_parts.append(
                f"[Source {i} - {chunk.section_title} (Pages {chunk.page_start}-{chunk.page_end})]\n"
                f"{chunk.content}\n"
            )
        
        context = "\n".join(context_parts)
        
        # Default system prompt for RAG
        if system_prompt is None:
            system_prompt = """You are a helpful assistant that answers questions based on the provided context.
Use only the information from the context to answer questions.
If the context doesn't contain relevant information, say so.
Always cite your sources by mentioning the section title and page numbers."""
        
        # Build messages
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
    
    async def analyze_image(
        self,
        image: ExtractedImage,
        query: Optional[str] = None
    ) -> str:
        """
        Analyze an image using a vision-capable model.
        
        Note: GROQ's Qwen models may have limited vision support.
        This method is prepared for when vision models are available.
        
        Args:
            image: Extracted image to analyze
            query: Optional specific question about the image
            
        Returns:
            Image analysis/description
        """
        if not self.client:
            raise ValueError("GROQ client not initialized. Check API key.")
        
        # Get base64 image data
        if image.base64_data:
            image_data = image.base64_data
        elif Path(image.image_path).exists():
            with open(image.image_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode("utf-8")
        else:
            return "Image not available for analysis"
        
        # Build the prompt
        if query:
            prompt = f"Please analyze this image and answer: {query}"
        else:
            prompt = "Please describe this image in detail, including any text, charts, diagrams, or figures present."
        
        # Note: Vision model support varies by provider
        # This is structured for OpenAI-compatible vision APIs
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{image.image_format};base64,{image_data}"
                        }
                    }
                ]
            }
        ]
        
        try:
            # Try with vision model if available
            # Fall back to text description if vision not supported
            response = await self.client.chat.completions.create(
                model=self.text_model,  # May need vision-specific model
                messages=messages,
                temperature=0.5,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.warning(f"Vision analysis may not be supported: {e}")
            # Fallback: return caption if available
            if image.caption:
                return f"Image caption: {image.caption}"
            return f"Image on page {image.page_number} ({image.width}x{image.height} {image.image_format})"
    
    async def summarize_chunk(self, chunk: Chunk) -> str:
        """
        Generate a summary of a chunk for indexing purposes.
        
        Args:
            chunk: Chunk to summarize
            
        Returns:
            Summary text
        """
        if not self.client:
            raise ValueError("GROQ client not initialized")
        
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that creates concise summaries."
            },
            {
                "role": "user",
                "content": f"Summarize this text in 2-3 sentences:\n\n{chunk.content}"
            }
        ]
        
        try:
            response = await self.client.chat.completions.create(
                model=self.text_model,
                messages=messages,
                temperature=0.3,
                max_tokens=200
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error summarizing chunk: {e}")
            return ""
    
    async def generate_table_description(
        self,
        table_markdown: str,
        context: Optional[str] = None
    ) -> str:
        """
        Generate a natural language description of a table.
        
        Args:
            table_markdown: Table in markdown format
            context: Optional surrounding context
            
        Returns:
            Natural language description
        """
        if not self.client:
            raise ValueError("GROQ client not initialized")
        
        prompt = "Describe this table's content and key insights:\n\n"
        if context:
            prompt += f"Context: {context}\n\n"
        prompt += f"Table:\n{table_markdown}"
        
        messages = [
            {
                "role": "system",
                "content": "You are a data analyst that provides clear descriptions of tabular data."
            },
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = await self.client.chat.completions.create(
                model=self.text_model,
                messages=messages,
                temperature=0.5,
                max_tokens=500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error describing table: {e}")
            return ""
    
    async def multimodal_query(
        self,
        query: str,
        text_context: List[RetrievedChunk],
        images: List[ExtractedImage]
    ) -> str:
        """
        Handle a query that involves both text and images.
        
        Args:
            query: User query
            text_context: Retrieved text chunks
            images: Relevant images
            
        Returns:
            Response incorporating both text and image context
        """
        if not self.client:
            raise ValueError("GROQ client not initialized")
        
        # Build text context
        context_parts = []
        for chunk in text_context:
            context_parts.append(
                f"[{chunk.section_title}]\n{chunk.content}"
            )
        
        # Add image descriptions
        image_descriptions = []
        for img in images:
            if img.analysis:
                image_descriptions.append(
                    f"[Image on page {img.page_number}]: {img.analysis}"
                )
            elif img.caption:
                image_descriptions.append(
                    f"[Image on page {img.page_number}]: {img.caption}"
                )
        
        full_context = "\n\n".join(context_parts)
        if image_descriptions:
            full_context += "\n\nRelevant Images:\n" + "\n".join(image_descriptions)
        
        messages = [
            {
                "role": "system",
                "content": """You are a helpful assistant that answers questions using both text and image information.
Reference specific sources and images when answering."""
            },
            {
                "role": "user",
                "content": f"Context:\n{full_context}\n\nQuestion: {query}"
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
            logger.error(f"Error in multimodal query: {e}")
            raise


# Global LLM service instance
llm_service = LLMService()


def get_llm_service() -> LLMService:
    """Dependency for getting LLM service."""
    return llm_service
