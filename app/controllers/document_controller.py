"""
Document controller with business logic.
"""
from typing import List, Optional
from pathlib import Path
import logging
import uuid

from app.repositories import DocumentRepository, CategoryRepository, ChunkRepository
from app.schemas import (
    DocumentMetadata, 
    DocumentStatus, 
    DocumentUploadResponse,
    ExtractedImage,
    ExtractedTable
)
from app.utils.exceptions import DocumentNotFoundError, CategoryNotFoundError, ProcessingError

logger = logging.getLogger(__name__)


class DocumentController:
    """Controller for document operations."""
    
    def __init__(
        self,
        document_repo: DocumentRepository,
        category_repo: CategoryRepository,
        chunk_repo: ChunkRepository,
        indexer,  # Injected service
        pdf_parser,  # Injected service
        chunker,  # Injected service
        image_embedder,  # Injected service
        settings
    ):
        self.document_repo = document_repo
        self.category_repo = category_repo
        self.chunk_repo = chunk_repo
        self.indexer = indexer
        self.pdf_parser = pdf_parser
        self.chunker = chunker
        self.image_embedder = image_embedder
        self.settings = settings
    
    async def upload_document(
        self,
        category_id: str,
        filename: str,
        file_path: Path,
        file_size: int
    ) -> DocumentUploadResponse:
        """Upload and process a document."""
        # Verify category exists
        category = await self.category_repo.get_by_id(category_id)
        if not category:
            raise CategoryNotFoundError(category_id)
        
        # Create document record
        document_id = f"doc_{uuid.uuid4().hex[:12]}"
        document = DocumentMetadata(
            document_id=document_id,
            category_id=category_id,
            filename=filename,
            file_path=str(file_path),
            file_size=file_size,
            page_count=0,
            status=DocumentStatus.PENDING
        )
        
        await self.document_repo.create(document)
        await self.category_repo.increment_document_count(category_id, 1)
        
        return DocumentUploadResponse(
            document_id=document_id,
            category_id=category_id,
            filename=filename,
            message="Document uploaded. Processing started.",
            status=DocumentStatus.PENDING
        )
    
    async def process_document(self, document_id: str) -> None:
        """Process a document (parse, chunk, index)."""
        document = await self.document_repo.get_by_id(document_id)
        if not document:
            raise DocumentNotFoundError(document_id)
        
        try:
            # Update status
            await self.document_repo.update_status(document_id, DocumentStatus.PROCESSING)
            
            # Parse PDF - returns dict with sections, tables, toc, markdown, document
            parsed = self.pdf_parser.parse_document(document.file_path, document_id)
            
            sections = parsed.get("sections", [])
            tables = parsed.get("tables", [])
            
            # Get images if image extractor was used
            images = []
            if "document" in parsed:
                from app.services.image_extractor import get_image_extractor
                image_extractor = get_image_extractor()
                images = image_extractor.extract_images_from_docling(
                    parsed["document"], 
                    document_id,
                    save_to_disk=True,
                    category_id=document.category_id
                )
            
            # Create chunks from sections
            chunks = self.chunker.chunk_sections(
                document_id=document_id,
                sections=sections,
                images=images,
                tables=tables,
                category_id=document.category_id
            )
            
            # Store chunks in MongoDB
            await self.chunk_repo.store_chunks(chunks)
            
            # Index chunks in Qdrant
            self.indexer.index_document(chunks)
            
            # Store images and tables
            if images:
                await self.document_repo.store_images(images)
                
                # Generate embeddings for images
                try:
                    # Collect image paths/objects for batch embedding
                    image_files = [] 
                    for img in images:
                         if img.image_path and Path(img.image_path).exists():
                             image_files.append(img.image_path)
                         else:
                             image_files.append(None)
                    
                    if any(image_files): # Check if we have valid files
                        # The embedder handles None in the list by returning None for that position
                        embeddings = self.image_embedder.embed_images_batch(image_files)
                        
                        # Prepare objects for indexing
                        image_dicts = []
                        valid_count = 0
                        
                        if len(embeddings) != len(images):
                            logger.warning(f"Embedding count mismatch: {len(embeddings)} vs {len(images)}")
                        
                        for i, img in enumerate(images):
                            # Safety check for index and None value
                            if i < len(embeddings) and embeddings[i] is not None:
                                image_dicts.append({
                                    "image_id": img.image_id,
                                    "page_number": img.page_number,
                                    "embedding": embeddings[i],
                                    "section_title": img.section_title or "",
                                    "caption": img.caption or "",
                                    "image_path": img.image_path,
                                    "width": img.width,
                                    "height": img.height
                                })
                                valid_count += 1
                        
                        if image_dicts:
                            self.indexer.index_images(image_dicts, document_id)
                            logger.info(f"Indexed {valid_count} images with embeddings")
                        else:
                            logger.warning("No valid images with embeddings to index")
                    else:
                         logger.warning("No valid image files found for embedding generation")

                except Exception as e:
                    logger.error(f"Failed to generate image embeddings: {e}")
                    import traceback
                    logger.error(traceback.format_exc())
            
            if tables:
                await self.document_repo.store_tables(tables)
                # Index tables as searchable text
                table_dicts = [{"table_id": t.table_id, "headers": t.headers, "rows": t.rows, "markdown_content": t.markdown_content} for t in tables]
                self.indexer.index_tables(table_dicts, document_id)
            
            # Update status
            await self.document_repo.update_status(document_id, DocumentStatus.COMPLETED)
            logger.info(f"Document processed successfully: {document_id}")
            
        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            await self.document_repo.update_status(
                document_id, 
                DocumentStatus.FAILED, 
                str(e)
            )
            raise ProcessingError(str(e))
    
    async def get_document(self, document_id: str) -> DocumentMetadata:
        """Get a document by ID."""
        document = await self.document_repo.get_by_id(document_id)
        if not document:
            raise DocumentNotFoundError(document_id)
        return document
    
    async def list_documents(self, category_id: Optional[str] = None) -> List[DocumentMetadata]:
        """List documents, optionally filtered by category."""
        if category_id:
            return await self.document_repo.get_by_category(category_id)
        return await self.document_repo.get_all()
    
    async def delete_document(self, document_id: str) -> bool:
        """Delete a document and all related data."""
        document = await self.document_repo.get_by_id(document_id)
        if not document:
            raise DocumentNotFoundError(document_id)
        
        # Delete from vector store
        self.indexer.delete_document_from_index(document_id)
        
        # Delete chunks
        await self.chunk_repo.delete_by_document(document_id)
        
        # Delete document (includes images and tables)
        deleted = await self.document_repo.delete(document_id)
        
        if deleted:
            # Update category count
            await self.category_repo.increment_document_count(
                document.category_id, -1
            )
        
        return deleted
    
    async def get_document_images(self, document_id: str) -> List[ExtractedImage]:
        """Get all images for a document."""
        document = await self.document_repo.get_by_id(document_id)
        if not document:
            raise DocumentNotFoundError(document_id)
        return await self.document_repo.get_images_by_document(document_id)
    
    async def get_document_tables(self, document_id: str) -> List[ExtractedTable]:
        """Get all tables for a document."""
        document = await self.document_repo.get_by_id(document_id)
        if not document:
            raise DocumentNotFoundError(document_id)
        return await self.document_repo.get_tables_by_document(document_id)
