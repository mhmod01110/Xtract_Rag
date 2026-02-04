"""
Section-based chunking service with configurable overlap.
Chunks documents based on TOC structure with 20% overlap between chunks.
"""
from typing import List, Optional, Tuple
import logging
import uuid

from app.config.settings import get_settings
from app.schemas import (
    Chunk, 
    ParsedSection, 
    ExtractedImage, 
    ExtractedTable,
    TOCEntry
)

logger = logging.getLogger(__name__)


class SectionChunker:
    """
    Chunks documents by section with configurable overlap.
    Maintains associations between chunks, images, and tables.
    """
    
    def __init__(self, overlap_percentage: Optional[float] = None):
        self.settings = get_settings()
        self.overlap_percentage = overlap_percentage or self.settings.chunk_overlap_percentage
    
    def chunk_sections(
        self,
        document_id: str,
        sections: List[ParsedSection],
        images: List[ExtractedImage],
        tables: List[ExtractedTable],
        category_id: str = ""
    ) -> List[Chunk]:
        """
        Create chunks from parsed sections with overlap.
        
        Args:
            document_id: Document ID
            sections: Parsed sections from PDF
            images: All extracted images
            tables: All extracted tables
            category_id: Category ID for filtering
            
        Returns:
            List of chunks with metadata and associations
        """
        chunks = []
        chunk_index = 0
        
        for section in sections:
            section_chunks = self._chunk_section(
                document_id=document_id,
                section=section,
                images=images,
                tables=tables,
                start_index=chunk_index,
                category_id=category_id
            )
            chunks.extend(section_chunks)
            chunk_index += len(section_chunks)
        
        # Apply overlap between consecutive chunks
        chunks = self._apply_overlap(chunks)
        
        logger.info(f"Created {len(chunks)} chunks from {len(sections)} sections")
        return chunks
    
    def _chunk_section(
        self,
        document_id: str,
        section: ParsedSection,
        images: List[ExtractedImage],
        tables: List[ExtractedTable],
        start_index: int,
        category_id: str = ""
    ) -> List[Chunk]:
        """
        Chunk a single section, potentially splitting if too large.
        """
        content = section.content
        section_title = section.title
        
        # Get images for this section's page range
        section_images = [
            img for img in images
            if section.page_start <= img.page_number <= section.page_end
        ]
        
        # Get tables for this section
        section_tables = [
            tbl for tbl in tables
            if section.page_start <= tbl.page_number <= section.page_end
        ]
        
        # Check if section needs to be split
        if len(content) <= self.settings.max_chunk_size:
            # Section fits in one chunk
            chunk = Chunk(
                chunk_id=f"{document_id}_chunk_{start_index}",
                document_id=document_id,
                category_id=category_id,
                section_title=section_title,
                content=content,
                page_start=section.page_start,
                page_end=section.page_end,
                chunk_index=start_index,
                image_ids=[img.image_id for img in section_images],
                table_ids=[tbl.table_id for tbl in section_tables],
                metadata={
                    "section_level": section.level,
                    "has_tables": len(section_tables) > 0,
                    "has_images": len(section_images) > 0,
                    "table_count": len(section_tables),
                    "image_count": len(section_images),
                }
            )
            return [chunk]
        else:
            # Split section into multiple chunks
            return self._split_large_section(
                document_id=document_id,
                section=section,
                images=section_images,
                tables=section_tables,
                start_index=start_index,
                category_id=category_id
            )
    
    def _split_large_section(
        self,
        document_id: str,
        section: ParsedSection,
        images: List[ExtractedImage],
        tables: List[ExtractedTable],
        start_index: int,
        category_id: str = ""
    ) -> List[Chunk]:
        """
        Split a large section into multiple chunks using recursive character splitting.
        """
        content = section.content
        chunk_size = self.settings.max_chunk_size
        chunk_overlap = int(chunk_size * self.overlap_percentage)
        
        # Recursive splitting logic
        text_chunks = self._recursive_split(content, chunk_size, chunk_overlap)
        
        chunks = []
        chunk_idx = start_index
        
        for i, chunk_text in enumerate(text_chunks):
            # Calculate rough page mapping
            # This is an approximation since we don't have per-character page mapping
            total_len = len(content)
            if total_len == 0:
                total_len = 1
                
            # Find start position of this chunk in original content
            # Note: This is imperfect if there are duplicate text blocks, but sufficient for estimation
            # A better way would be to track start_index in recursive split, but let's approximate for now
            start_pos = content.find(chunk_text)
            if start_pos == -1: 
                start_pos = 0 # Fallback
                
            end_pos = start_pos + len(chunk_text)
            
            # Map position to page range
            total_pages = section.page_end - section.page_start + 1
            
            page_start_ratio = start_pos / total_len
            page_end_ratio = end_pos / total_len
            
            chunk_page_start = section.page_start + int(page_start_ratio * total_pages)
            chunk_page_end = section.page_start + int(page_end_ratio * total_pages)
            
            # Clamp to section bounds
            chunk_page_start = max(section.page_start, min(chunk_page_start, section.page_end))
            chunk_page_end = max(section.page_start, min(chunk_page_end, section.page_end))
            
            # Get associated images/tables for this page range
            chunk_images = [
                img for img in images
                if chunk_page_start <= img.page_number <= chunk_page_end
            ]
            
            chunk_tables = [
                tbl for tbl in tables
                if chunk_page_start <= tbl.page_number <= chunk_page_end
            ]
            
            chunk = Chunk(
                chunk_id=f"{document_id}_chunk_{chunk_idx}",
                document_id=document_id,
                category_id=category_id,
                section_title=section.title,
                content=chunk_text,
                page_start=chunk_page_start,
                page_end=chunk_page_end,
                chunk_index=chunk_idx,
                image_ids=[img.image_id for img in chunk_images],
                table_ids=[tbl.table_id for tbl in chunk_tables],
                metadata={
                    "section_level": section.level,
                    "is_split": True,
                    "split_part": i + 1,
                    "total_parts": len(text_chunks),
                    "has_tables": len(chunk_tables) > 0,
                    "has_images": len(chunk_images) > 0,
                }
            )
            chunks.append(chunk)
            chunk_idx += 1
            
        return chunks

    def _recursive_split(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """
        Recursively split text by separators.
        Separators: \n\n (paragraph), \n (line), . (sentence), space, empty string.
        """
        separators = ["\n\n", "\n", ". ", " ", ""]
        return self._split_text(text, separators, chunk_size, chunk_overlap)

    def _split_text(self, text: str, separators: List[str], chunk_size: int, chunk_overlap: int) -> List[str]:
        """
        Helper for recursive splitting.
        """
        final_chunks = []
        
        # Get appropriate separator
        separator = separators[-1]
        new_separators = []
        
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                new_separators = separators[i+1:]
                break
                
        # Split text
        splits = [text]
        if separator:
            splits = text.split(separator)
        
        # Check if we need to merge splits
        good_splits = []
        current_doc = []
        current_length = 0
        
        for s in splits:
            s_len = len(s)
            if separator:
                s_len += len(separator)
                
            if current_length + s_len > chunk_size:
                if current_doc:
                    # Join current doc and add to results
                    doc_text = (separator or "").join(current_doc)
                    if doc_text.strip():
                        good_splits.append(doc_text)
                    
                    # Reset
                    current_doc = []
                    current_length = 0
                
                # If this single split is still too big, recurse
                if s_len > chunk_size and new_separators:
                    sub_splits = self._split_text(s, new_separators, chunk_size, chunk_overlap)
                    good_splits.extend(sub_splits)
                else:
                    current_doc.append(s)
                    current_length += s_len
            else:
                current_doc.append(s)
                current_length += s_len
        
        # Add remaining
        if current_doc:
            doc_text = (separator or "").join(current_doc)
            if doc_text.strip():
                good_splits.append(doc_text)
                
        # Apply overlap to consecutive splits if needed logic dictates it
        # For simplicity here, we return the splits. 
        # Ideally, we would merge small splits to reach chunk_size with overlap.
        # But this basic recursive structure is cleaner than the previous iterative one.
        
        return good_splits
    
    def _apply_overlap(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Apply overlap between consecutive chunks.
        Stores overlapping text in overlap_start and overlap_end fields.
        """
        if not chunks or len(chunks) < 2:
            return chunks
        
        for i in range(len(chunks)):
            chunk = chunks[i]
            content_len = len(chunk.content)
            overlap_chars = int(content_len * self.overlap_percentage)
            
            # Overlap with previous chunk (start of current chunk)
            if i > 0:
                prev_chunk = chunks[i - 1]
                prev_content = prev_chunk.content
                # Get the end of previous chunk as overlap_start
                overlap_start_text = prev_content[-overlap_chars:] if len(prev_content) > overlap_chars else prev_content
                chunk.overlap_start = overlap_start_text.strip()
            
            # Overlap with next chunk (end of current chunk)
            if i < len(chunks) - 1:
                # Get the end of current chunk as overlap_end
                overlap_end_text = chunk.content[-overlap_chars:] if content_len > overlap_chars else chunk.content
                chunk.overlap_end = overlap_end_text.strip()
        
        logger.info(f"Applied {self.overlap_percentage*100}% overlap to {len(chunks)} chunks")
        return chunks
    
    def chunk_by_token_count(
        self,
        document_id: str,
        content: str,
        section_title: str,
        page_start: int,
        page_end: int,
        max_tokens: int = 500,
        start_index: int = 0
    ) -> List[Chunk]:
        """
        Alternative chunking method based on approximate token count.
        Useful for LLM context length management.
        """
        # Rough approximation: 1 token ≈ 4 characters
        char_limit = max_tokens * 4
        
        chunks = []
        current_pos = 0
        chunk_idx = start_index
        
        while current_pos < len(content):
            end_pos = min(current_pos + char_limit, len(content))
            
            if end_pos < len(content):
                split_pos = self._find_split_point(content, current_pos, end_pos)
            else:
                split_pos = end_pos
            
            chunk_content = content[current_pos:split_pos].strip()
            
            if chunk_content:
                chunk = Chunk(
                    chunk_id=f"{document_id}_chunk_{chunk_idx}",
                    document_id=document_id,
                    section_title=section_title,
                    content=chunk_content,
                    page_start=page_start,
                    page_end=page_end,
                    chunk_index=chunk_idx,
                    metadata={"chunking_method": "token_count"}
                )
                chunks.append(chunk)
                chunk_idx += 1
            
            current_pos = split_pos
        
        return self._apply_overlap(chunks)
    
    def get_chunk_with_context(
        self,
        chunks: List[Chunk],
        chunk_index: int
    ) -> str:
        """
        Get chunk content with overlap context included.
        Useful for retrieval-augmented generation.
        """
        if chunk_index < 0 or chunk_index >= len(chunks):
            return ""
        
        chunk = chunks[chunk_index]
        parts = []
        
        if chunk.overlap_start:
            parts.append(f"[Context from previous section:]\n{chunk.overlap_start}\n\n")
        
        parts.append(chunk.content)
        
        if chunk.overlap_end:
            parts.append(f"\n\n[Continues in next section:]\n{chunk.overlap_end}")
        
        return "".join(parts)
