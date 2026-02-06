"""
FIXED Chunker - Tables are COMPLETELY EXCLUDED from chunks.

Key Changes:
1. Removes table markdown from section content BEFORE chunking
2. Replaces tables with lightweight placeholders
3. Only stores table_ids as references, NOT content
4. Guarantees no table data in chunks collection
"""
from typing import List, Optional
import logging
import uuid
import re

from app.config.settings import get_settings
from app.schemas import (
    Chunk, 
    ParsedSection, 
    ExtractedImage, 
    ExtractedTable
)

logger = logging.getLogger(__name__)


def strip_base64_images(text: str) -> str:
    """Remove base64 image data URIs from text."""
    pattern = r'!\[([^\]]*)\]\(data:image/[^;]+;base64,[^\)]+\)'
    
    def replacement(match):
        alt_text = match.group(1)
        return f'[Image: {alt_text}]' if alt_text else '[Image]'
    
    cleaned = re.sub(pattern, replacement, text)
    cleaned = re.sub(r'data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+', '[Image removed]', cleaned)
    
    return cleaned


def remove_tables_from_content(
    content: str, 
    tables: List[ExtractedTable]
) -> str:
    """
    Remove ALL table markdown from content.
    Replace with lightweight placeholders.
    
    This ensures NO table data is stored in chunks.
    """
    cleaned_content = content
    
    for table in tables:
        if not table.markdown_content:
            continue
        
        # Try to find and replace the table markdown
        if table.markdown_content in cleaned_content:
            # Replace with placeholder
            placeholder = (
                f"\n[Table {table.table_id.split('_table_')[-1]}: "
                f"See page {table.page_number}"
            )
            if table.section_title:
                placeholder += f" in section '{table.section_title}'"
            placeholder += f"]\n<!-- table_id: {table.table_id} -->\n"
            
            cleaned_content = cleaned_content.replace(
                table.markdown_content,
                placeholder
            )
            logger.debug(f"Removed table {table.table_id} from content")
    
    # Also remove any remaining table-like structures
    # (in case markdown format is slightly different)
    cleaned_content = remove_markdown_tables_regex(cleaned_content)
    
    return cleaned_content


def remove_markdown_tables_regex(text: str) -> str:
    """
    Remove markdown tables using regex patterns.
    Catches tables that might not match exactly.
    """
    # Pattern: lines with multiple pipes (markdown table)
    # Example: | col1 | col2 | col3 |
    lines = text.split('\n')
    cleaned_lines = []
    in_table = False
    table_lines = []
    
    for line in lines:
        # Check if this looks like a table line
        pipe_count = line.count('|')
        is_separator = '---' in line or '===' in line
        
        if pipe_count >= 2 or (is_separator and in_table):
            # This is part of a table
            in_table = True
            table_lines.append(line)
        else:
            if in_table:
                # End of table
                if len(table_lines) >= 2:  # Valid table (at least header + separator)
                    cleaned_lines.append("[Table removed - see tables collection]")
                else:
                    # Not a valid table, keep the lines
                    cleaned_lines.extend(table_lines)
                
                table_lines = []
                in_table = False
            
            cleaned_lines.append(line)
    
    # Handle case where text ends with a table
    if in_table and len(table_lines) >= 2:
        cleaned_lines.append("[Table removed - see tables collection]")
    
    return '\n'.join(cleaned_lines)


class SectionChunker:
    """
    Chunks documents by section with NO tables in chunks.
    
    GUARANTEE: No table markdown is stored in chunks collection.
    Tables are only referenced by table_id.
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
        Create chunks from sections.
        
        CRITICAL: Tables are REMOVED from content before chunking.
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
        
        # Apply overlap (which is also cleaned)
        chunks = self._apply_overlap(chunks)
        
        logger.info(f"Created {len(chunks)} chunks (tables excluded)")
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
        Chunk a single section.
        
        Step 1: Strip base64 images
        Step 2: Remove ALL tables
        Step 3: Chunk the clean content
        """
        # Get tables for this section
        section_tables = [
            tbl for tbl in tables
            if section.page_start <= tbl.page_number <= section.page_end
        ]
        
        # STEP 1: Clean base64 images
        content = strip_base64_images(section.content)
        
        # STEP 2: Remove ALL table markdown
        content = remove_tables_from_content(content, section_tables)
        
        # Additional safety: remove any remaining table-like structures
        content = remove_markdown_tables_regex(content)
        
        # Log size reduction
        original_size = len(section.content)
        cleaned_size = len(content)
        if original_size > cleaned_size:
            reduction = 100 * (1 - cleaned_size / original_size)
            logger.debug(
                f"Section '{section.title}': {original_size} → {cleaned_size} chars "
                f"({reduction:.1f}% reduction)"
            )
        
        section_title = section.title
        
        # Get images for this section
        section_images = [
            img for img in images
            if section.page_start <= img.page_number <= section.page_end
        ]
        
        # Check if section fits in one chunk
        if len(content) <= self.settings.max_chunk_size:
            chunk = Chunk(
                chunk_id=f"{document_id}_chunk_{start_index}",
                document_id=document_id,
                category_id=category_id,
                section_title=section_title,
                content=content,  # CLEAN content (no tables)
                page_start=section.page_start,
                page_end=section.page_end,
                chunk_index=start_index,
                image_ids=[img.image_id for img in section_images],
                table_ids=self._extract_table_ids(content, section_tables),  # Use explicit extraction
                metadata={
                    "section_level": section.level,
                    "has_tables": len(section_tables) > 0,
                    "has_images": len(section_images) > 0,
                    "table_count": len(section_tables),
                    "image_count": len(section_images),
                    "tables_removed": True  # Flag to indicate tables were removed
                }
            )
            return [chunk]
        else:
            return self._split_large_section(
                document_id=document_id,
                section=section,
                content=content,  # Pass cleaned content
                images=section_images,
                tables=section_tables,
                start_index=start_index,
                category_id=category_id
            )
    
    def _split_large_section(
        self,
        document_id: str,
        section: ParsedSection,
        content: str,  # Already cleaned
        images: List[ExtractedImage],
        tables: List[ExtractedTable],
        start_index: int,
        category_id: str = ""
    ) -> List[Chunk]:
        """
        Split large section into chunks.
        Content is already cleaned (no tables).
        """
        chunk_size = self.settings.max_chunk_size
        chunk_overlap = int(chunk_size * self.overlap_percentage)
        
        text_chunks = self._recursive_split(content, chunk_size, chunk_overlap)
        
        chunks = []
        chunk_idx = start_index
        
        for i, chunk_text in enumerate(text_chunks):
            # Calculate page range (approximate)
            total_len = len(content)
            if total_len == 0:
                total_len = 1
            
            start_pos = content.find(chunk_text)
            if start_pos == -1:
                start_pos = 0
                
            end_pos = start_pos + len(chunk_text)
            
            total_pages = section.page_end - section.page_start + 1
            
            page_start_ratio = start_pos / total_len
            page_end_ratio = end_pos / total_len
            
            chunk_page_start = section.page_start + int(page_start_ratio * total_pages)
            chunk_page_end = section.page_start + int(page_end_ratio * total_pages)
            
            # Clamp to section bounds
            chunk_page_start = max(section.page_start, min(chunk_page_start, section.page_end))
            chunk_page_end = max(section.page_start, min(chunk_page_end, section.page_end))
            
            # Get images for this chunk's page range
            chunk_images = [
                img for img in images
                if chunk_page_start <= img.page_number <= chunk_page_end
            ]
            
            # Get tables for this chunk's page range
            # Note: tables are NOT in content, just referenced
            # Get tables for this chunk (Explicit scan + fallback)
            # Note: tables are NOT in content, just referenced
            chunk_table_ids = self._extract_table_ids(chunk_text, tables)
            
            # Fallback: if no ID found but page matches, include it (safety net)
            if not chunk_table_ids:
                 chunk_table_ids = [
                    tbl.table_id for tbl in tables
                    if chunk_page_start <= tbl.page_number <= chunk_page_end
                ]
            
            chunk = Chunk(
                chunk_id=f"{document_id}_chunk_{chunk_idx}",
                document_id=document_id,
                category_id=category_id,
                section_title=section.title,
                content=chunk_text,  # CLEAN (no tables)
                page_start=chunk_page_start,
                page_end=chunk_page_end,
                chunk_index=chunk_idx,
                image_ids=[img.image_id for img in chunk_images],
                table_ids=chunk_table_ids,  # Reference ONLY
                metadata={
                    "section_level": section.level,
                    "is_split": True,
                    "split_part": i + 1,
                    "total_parts": len(text_chunks),
                    "has_tables": len(chunk_table_ids) > 0,
                    "has_images": len(chunk_images) > 0,
                    "tables_removed": True
                }
            )
            chunks.append(chunk)
            chunk_idx += 1
            
        return chunks

    def _recursive_split(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """Recursively split text by separators."""
        separators = ["\n\n", "\n", ". ", " ", ""]
        return self._split_text(text, separators, chunk_size, chunk_overlap)

    def _split_text(self, text: str, separators: List[str], chunk_size: int, chunk_overlap: int) -> List[str]:
        """Helper for recursive splitting."""
        final_chunks = []
        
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
        
        splits = [text]
        if separator:
            splits = text.split(separator)
        
        good_splits = []
        current_doc = []
        current_length = 0
        
        for s in splits:
            s_len = len(s)
            if separator:
                s_len += len(separator)
                
            if current_length + s_len > chunk_size:
                if current_doc:
                    doc_text = (separator or "").join(current_doc)
                    if doc_text.strip():
                        good_splits.append(doc_text)
                    
                    current_doc = []
                    current_length = 0
                
                if s_len > chunk_size and new_separators:
                    sub_splits = self._split_text(s, new_separators, chunk_size, chunk_overlap)
                    good_splits.extend(sub_splits)
                else:
                    current_doc.append(s)
                    current_length += s_len
            else:
                current_doc.append(s)
                current_length += s_len
        
        if current_doc:
            doc_text = (separator or "").join(current_doc)
            if doc_text.strip():
                good_splits.append(doc_text)
                
        return good_splits
    
    def _apply_overlap(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Apply overlap between chunks.
        Overlap content is also cleaned (no tables).
        """
        if not chunks or len(chunks) < 2:
            return chunks
        
        for i in range(len(chunks)):
            chunk = chunks[i]
            content_len = len(chunk.content)
            overlap_chars = int(content_len * self.overlap_percentage)
            
            if i > 0:
                prev_chunk = chunks[i - 1]
                prev_content = prev_chunk.content
                overlap_start_text = prev_content[-overlap_chars:] if len(prev_content) > overlap_chars else prev_content
                
                # Clean overlap (should already be clean, but double-check)
                overlap_start_text = strip_base64_images(overlap_start_text)
                chunk.overlap_start = overlap_start_text.strip()
            
            if i < len(chunks) - 1:
                overlap_end_text = chunk.content[-overlap_chars:] if content_len > overlap_chars else chunk.content
                
                # Clean overlap
                overlap_end_text = strip_base64_images(overlap_end_text)
                chunk.overlap_end = overlap_end_text.strip()
        
        logger.info(f"Applied {self.overlap_percentage*100}% overlap (cleaned)")
        return chunks
    
    def _extract_table_ids(self, content: str, tables: List[ExtractedTable]) -> List[str]:
        """
        Extract table IDs from content markers.
        Format: <!-- table_id: {table_id} -->
        """
        found_ids = []
        
        # Method 1: Regex scan for markers
        matches = re.findall(r'<!-- table_id: ([^ ]+) -->', content)
        if matches:
            found_ids.extend(matches)
        
        # Method 2: Check known IDs (fallback if regex fails)
        for tbl in tables:
            if tbl.table_id not in found_ids:
                # Check for marker manually
                marker = f"<!-- table_id: {tbl.table_id} -->"
                if marker in content:
                    found_ids.append(tbl.table_id)
        
        return list(set(found_ids))  # Deduplicate

    def verify_no_tables_in_chunks(self, chunks: List[Chunk]) -> bool:
        """
        Verification function: Check that NO chunks contain table markdown.
        
        Returns True if all chunks are clean (no tables).
        """
        for chunk in chunks:
            # Check for table indicators
            if '|' in chunk.content and '---' in chunk.content:
                # Might be a table
                lines = chunk.content.split('\n')
                pipe_lines = [line for line in lines if line.count('|') >= 2]
                
                if len(pipe_lines) >= 2:
                    logger.error(
                        f"VERIFICATION FAILED: Chunk {chunk.chunk_id} contains table markdown!"
                    )
                    logger.error(f"First 200 chars: {chunk.content[:200]}")
                    return False
            
            # Check overlaps too
            if chunk.overlap_start and '|' in chunk.overlap_start:
                if chunk.overlap_start.count('|') >= 4:
                    logger.warning(f"Table-like content in overlap_start of {chunk.chunk_id}")
            
            if chunk.overlap_end and '|' in chunk.overlap_end:
                if chunk.overlap_end.count('|') >= 4:
                    logger.warning(f"Table-like content in overlap_end of {chunk.chunk_id}")
        
        logger.info(f"✅ Verification passed: {len(chunks)} chunks contain NO tables")
        return True