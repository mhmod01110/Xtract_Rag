"""
LlamaIndex indexer service with Qdrant vector store integration.
Handles document indexing and semantic search.
"""
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings as LlamaSettings
)
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from typing import List, Optional
import logging

from app.config.settings import get_settings
from app.schemas import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)


class LlamaIndexer:
    """
    LlamaIndex integration for document indexing and retrieval.
    Uses Qdrant as the vector store.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.embed_model: Optional[HuggingFaceEmbedding] = None
        self.qdrant_client: Optional[QdrantClient] = None
        self.vector_store: Optional[QdrantVectorStore] = None
        self.index: Optional[VectorStoreIndex] = None
        self._initialized = False
        self._embedding_dim = 384  # Default for bge-small-en-v1.5
    
    def initialize(self) -> None:
        """Initialize embedding model and Qdrant vector store connection."""
        if self._initialized:
            return
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {self.settings.embedding_model}")
        self.embed_model = HuggingFaceEmbedding(
            model_name=self.settings.embedding_model
        )
        
        # Get embedding dimension
        test_embedding = self.embed_model.get_text_embedding("test")
        self._embedding_dim = len(test_embedding)
        logger.info(f"Embedding dimension: {self._embedding_dim}")
        
        # Set global settings for LlamaIndex
        LlamaSettings.embed_model = self.embed_model
        LlamaSettings.chunk_size = self.settings.max_chunk_size
        LlamaSettings.chunk_overlap = int(
            self.settings.max_chunk_size * self.settings.chunk_overlap_percentage
        )
        
        # Initialize Qdrant client
        try:
            if self.settings.qdrant_api_key:
                # Qdrant Cloud - use URL with API key
                self.qdrant_client = QdrantClient(
                    url=self.settings.qdrant_url,
                    api_key=self.settings.qdrant_api_key
                )
            else:
                # Local Qdrant - use URL for proper HTTP handling
                self.qdrant_client = QdrantClient(
                    url=self.settings.qdrant_url
                )
            
            # Create collection if it doesn't exist
            self._ensure_collection()
            
            # Initialize vector store for LlamaIndex queries
            # Note: If this fails due to version mismatch, we still have qdrant_client for direct ops
            try:
                self.vector_store = QdrantVectorStore(
                    client=self.qdrant_client,
                    collection_name=self.settings.qdrant_collection
                )
                logger.info(f"Initialized Qdrant vector store: {self.settings.qdrant_collection}")
            except Exception as vs_error:
                logger.warning(f"QdrantVectorStore init failed (using direct client): {vs_error}")
                self.vector_store = None
            
        except Exception as e:
            logger.warning(f"Could not connect to Qdrant: {e}")
            logger.info("Falling back to in-memory vector store")
            self.qdrant_client = None
            self.vector_store = None
        
        self._initialized = True
    
    def _ensure_collection(self) -> None:
        """Create Qdrant collections if they don't exist."""
        import httpx
        
        # Get collection names via direct HTTP to avoid parsing issues
        try:
            response = httpx.get(f"{self.settings.qdrant_url}/collections")
            collection_data = response.json()
            collection_names = [c["name"] for c in collection_data.get("result", {}).get("collections", [])]
        except Exception as e:
            logger.warning(f"Could not get collections via HTTP: {e}")
            collection_names = []
        
        # Text chunks collection
        if self.settings.qdrant_collection not in collection_names:
            self.qdrant_client.create_collection(
                collection_name=self.settings.qdrant_collection,
                vectors_config=VectorParams(
                    size=self._embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created Qdrant collection: {self.settings.qdrant_collection}")
        
        # Image embeddings collection (BGE-VL-base outputs 512 dimensions)
        image_collection = f"{self.settings.qdrant_collection}_images"
        image_dim = 512  # BGE-VL-base dimension
        
        # Delete and recreate image collection to ensure correct dimensions
        if image_collection in collection_names:
            try:
                # Use HTTP to check dimension
                resp = httpx.get(f"{self.settings.qdrant_url}/collections/{image_collection}")
                info = resp.json()
                existing_dim = info.get("result", {}).get("config", {}).get("params", {}).get("vectors", {}).get("size", 0)
                if existing_dim != image_dim:
                    logger.warning(f"Image collection has wrong dimension ({existing_dim}), deleting...")
                    httpx.delete(f"{self.settings.qdrant_url}/collections/{image_collection}")
                    collection_names.remove(image_collection)
            except Exception as e:
                logger.warning(f"Could not check/delete image collection: {e}")
                # Try to delete anyway if dimensions might be wrong
                try:
                    httpx.delete(f"{self.settings.qdrant_url}/collections/{image_collection}")
                    collection_names.remove(image_collection)
                except:
                    pass
        
        if image_collection not in collection_names:
            self.qdrant_client.create_collection(
                collection_name=image_collection,
                vectors_config=VectorParams(
                    size=image_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created Qdrant image collection: {image_collection} (dim={image_dim})")
        
        # Table embeddings collection (same dimension as text)
        table_collection = f"{self.settings.qdrant_collection}_tables"
        if table_collection not in collection_names:
            self.qdrant_client.create_collection(
                collection_name=table_collection,
                vectors_config=VectorParams(
                    size=self._embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created Qdrant table collection: {table_collection}")
    
    def create_nodes_from_chunks(
        self, 
        chunks: List[Chunk],
        include_overlap: bool = True
    ) -> List[TextNode]:
        """
        Create LlamaIndex TextNodes from chunks.
        
        Args:
            chunks: List of document chunks
            include_overlap: Whether to include overlap context
            
        Returns:
            List of TextNode objects for indexing
        """
        nodes = []
        
        for chunk in chunks:
            # Build content with optional overlap context
            if include_overlap and chunk.overlap_start:
                content = f"[Previous context:] {chunk.overlap_start}\n\n{chunk.content}"
            else:
                content = chunk.content
            
            # Create metadata
            metadata = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "section_title": chunk.section_title,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "chunk_index": chunk.chunk_index,
                "category_id": chunk.category_id,  # For category filtering
                "has_images": len(chunk.image_ids) > 0,
                "has_tables": len(chunk.table_ids) > 0,
                "image_ids": ",".join(chunk.image_ids) if chunk.image_ids else "",
                "table_ids": ",".join(chunk.table_ids) if chunk.table_ids else "",
            }
            
            # Add any additional metadata
            if chunk.metadata:
                metadata.update(chunk.metadata)
            
            node = TextNode(
                text=content,
                id_=chunk.chunk_id,
                metadata=metadata,
                excluded_embed_metadata_keys=["chunk_id", "image_ids", "table_ids", "category_id"],
                excluded_llm_metadata_keys=["chunk_id", "image_ids", "table_ids", "category_id"]
            )
            nodes.append(node)
        
        logger.info(f"Created {len(nodes)} TextNodes from chunks")
        return nodes
    
    def index_document(self, chunks: List[Chunk]) -> str:
        """
        Index document chunks into the Qdrant vector store.
        
        Args:
            chunks: List of chunks to index
            
        Returns:
            Document ID
        """
        if not self._initialized:
            self.initialize()
        
        if not chunks:
            raise ValueError("No chunks to index")
        
        document_id = chunks[0].document_id
        nodes = self.create_nodes_from_chunks(chunks)
        
        if self.qdrant_client:
            # Direct upsert to Qdrant for reliability
            from qdrant_client.models import PointStruct
            
            logger.info(f"Starting Qdrant indexing for {len(nodes)} nodes...")
            
            points = []
            for node in nodes:
                # Get embedding
                embedding = self.embed_model.get_text_embedding(node.text)
                
                point = PointStruct(
                    id=abs(hash(node.id_)) % (2**63),
                    vector=embedding,
                    payload={
                        "chunk_id": node.id_,
                        "document_id": document_id,
                        "text": node.text,
                        **node.metadata
                    }
                )
                points.append(point)
            
            logger.info(f"Created {len(points)} point objects, upserting to {self.settings.qdrant_collection}...")
            
            # Upsert in batches of 100
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self.qdrant_client.upsert(
                    collection_name=self.settings.qdrant_collection,
                    points=batch
                )
                logger.info(f"Upserted batch {i//batch_size + 1}: {len(batch)} points")
            
            logger.info(f"Indexed document {document_id} with {len(points)} chunks in Qdrant")
            
            # Create LlamaIndex index for querying (if vector_store available)
            if self.vector_store:
                self.index = VectorStoreIndex.from_vector_store(
                    vector_store=self.vector_store,
                    embed_model=self.embed_model
                )
        else:
            # Use in-memory store
            self.index = VectorStoreIndex(
                nodes,
                embed_model=self.embed_model
            )
            logger.info(f"Indexed document {document_id} with {len(nodes)} nodes in memory")
        
        return document_id
    
    def query(
        self,
        query_text: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        category_ids: Optional[List[str]] = None
    ) -> List[RetrievedChunk]:
        """
        Query the Qdrant index for relevant chunks.
        
        Args:
            query_text: Search query
            top_k: Number of results to return
            document_ids: Optional filter by document IDs
            category_ids: Optional filter by category IDs
            
        Returns:
            List of retrieved chunks with scores
        """
        if not self._initialized:
            self.initialize()
        
        if not self.index:
            # Try to load existing index from Qdrant
            if self.vector_store:
                self.index = VectorStoreIndex.from_vector_store(
                    vector_store=self.vector_store,
                    embed_model=self.embed_model
                )
            else:
                raise ValueError("Index not initialized. Call index_document first.")
        
        # Create retriever with filters if document_ids or category_ids specified
        filter_conditions = []
        
        if document_ids:
            from qdrant_client.models import FieldCondition, MatchAny
            filter_conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=document_ids)
                )
            )
        
        if category_ids:
            from qdrant_client.models import FieldCondition, MatchAny
            filter_conditions.append(
                FieldCondition(
                    key="category_id",
                    match=MatchAny(any=category_ids)
                )
            )
        
        if filter_conditions:
            from qdrant_client.models import Filter
            qdrant_filter = Filter(must=filter_conditions)
            retriever = self.index.as_retriever(
                similarity_top_k=top_k,
                vector_store_kwargs={"qdrant_filters": qdrant_filter}
            )
        else:
            retriever = self.index.as_retriever(similarity_top_k=top_k)
        
        try:
            nodes_with_scores = retriever.retrieve(query_text)
            
            # Convert to RetrievedChunk objects
            results = []
            for node_score in nodes_with_scores:
                node = node_score.node
                metadata = node.metadata
                
                retrieved = RetrievedChunk(
                    chunk_id=metadata.get("chunk_id", node.node_id),
                    content=node.text,
                    score=node_score.score or 0.0,
                    section_title=metadata.get("section_title", "Unknown"),
                    page_start=metadata.get("page_start", 0),
                    page_end=metadata.get("page_end", 0),
                    images=[],  # Will be populated by caller
                    tables=[]   # Will be populated by caller
                )
                results.append(retrieved)
            
            logger.info(f"Query '{query_text[:50]}...' returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error querying Qdrant index: {e}")
            raise
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Get embedding vector for text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        if not self._initialized:
            self.initialize()
        
        return self.embed_model.get_text_embedding(text)
    
    def delete_document_from_index(self, document_id: str) -> bool:
        """
        Delete all vectors for a document from Qdrant.
        
        Args:
            document_id: Document ID to delete
            
        Returns:
            Success status
        """
        if not self.qdrant_client:
            logger.warning("Qdrant client not configured for deletion")
            return False
        
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            
            self.qdrant_client.delete(
                collection_name=self.settings.qdrant_collection,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id)
                        )
                    ]
                )
            )
            logger.info(f"Deleted vectors for document {document_id} from Qdrant")
            return True
        except Exception as e:
            logger.error(f"Error deleting document from Qdrant: {e}")
            return False
    
    def get_collection_info(self) -> dict:
        """Get Qdrant collection statistics."""
        if not self.qdrant_client:
            return {"status": "not initialized"}
        
        try:
            info = self.qdrant_client.get_collection(self.settings.qdrant_collection)
            return {
                "collection_name": self.settings.qdrant_collection,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "status": info.status.value
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def hybrid_search(
        self,
        query_text: str,
        top_k: int = 5,
        alpha: float = 0.5
    ) -> List[RetrievedChunk]:
        """
        Perform hybrid search combining semantic and keyword matching.
        Note: Requires Qdrant with sparse vectors configured.
        
        Args:
            query_text: Search query
            top_k: Number of results
            alpha: Balance between semantic (1.0) and keyword (0.0) search
            
        Returns:
            Retrieved chunks
        """
        # For now, fall back to regular semantic search
        # Full hybrid search requires sparse vector configuration
        return self.query(query_text, top_k)
    
    def rerank_results(
        self,
        query_text: str,
        results: List[RetrievedChunk],
        top_k: int = 3
    ) -> List[RetrievedChunk]:
        """
        Rerank results using query term overlap.
        
        Args:
            query_text: Original query
            results: Initial results to rerank
            top_k: Number of results after reranking
            
        Returns:
            Reranked results
        """
        query_terms = set(query_text.lower().split())
        
        for result in results:
            content_terms = set(result.content.lower().split())
            overlap = len(query_terms & content_terms) / max(len(query_terms), 1)
            result.score = result.score * 0.7 + overlap * 0.3
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]
    
    # ============================================
    # Image Indexing Methods
    # ============================================
    
    def index_images(
        self, 
        images: List[dict],
        document_id: str
    ) -> int:
        """
        Index images with their CLIP embeddings into Qdrant.
        
        Args:
            images: List of dicts with 'image_id', 'embedding', and metadata
            document_id: Document ID for association
            
        Returns:
            Number of images indexed
        """
        if not self._initialized:
            self.initialize()
        
        if not self.qdrant_client or not images:
            return 0
        
        from qdrant_client.models import PointStruct
        
        image_collection = f"{self.settings.qdrant_collection}_images"
        points = []
        
        for i, img in enumerate(images):
            if not img.get("embedding"):
                continue
            
            point = PointStruct(
                id=hash(img["image_id"]) % (2**63),  # Convert to int ID
                vector=img["embedding"],
                payload={
                    "image_id": img["image_id"],
                    "document_id": document_id,
                    "page_number": img.get("page_number", 0),
                    "section_title": img.get("section_title", ""),
                    "caption": img.get("caption", ""),
                    "image_path": img.get("image_path", ""),
                    "width": img.get("width", 0),
                    "height": img.get("height", 0),
                }
            )
            points.append(point)
        
        if points:
            self.qdrant_client.upsert(
                collection_name=image_collection,
                points=points
            )
            logger.info(f"Indexed {len(points)} images for document {document_id}")
        
        return len(points)
    
    def index_tables(
        self, 
        tables: List[dict],
        document_id: str
    ) -> int:
        """
        Index tables as searchable text into Qdrant.
        
        Args:
            tables: List of table dicts with table_id, headers, rows, markdown, etc.
            document_id: Document ID for association
            
        Returns:
            Number of tables indexed
        """
        if not self._initialized:
            self.initialize()
        
        if not self.qdrant_client or not tables:
            return 0
        
        from qdrant_client.models import PointStruct
        
        table_collection = f"{self.settings.qdrant_collection}_tables"
        points = []
        
        for table in tables:
            # Convert table to searchable text
            table_text = self._table_to_text(table)
            if not table_text:
                continue
            
            # Get embedding using text embed model
            embedding = self.embed_model.get_text_embedding(table_text)
            
            # Get markdown content (handle both keys)
            markdown = table.get("markdown_content") or table.get("markdown", "")
            
            # Calculate row count if missing
            row_count = table.get("row_count", 0)
            if row_count == 0 and "rows" in table:
                row_count = len(table["rows"])
            
            point = PointStruct(
                id=abs(hash(table.get("table_id", str(len(points))))) % (2**63),
                vector=embedding,
                payload={
                    "table_id": table.get("table_id", ""),
                    "document_id": document_id,
                    "page_number": table.get("page_number", 0),
                    "headers": table.get("headers", []),
                    "row_count": row_count,
                    "markdown": markdown,
                    "section_title": table.get("section_title", ""),
                }
            )
            points.append(point)
        
        if points:
            self.qdrant_client.upsert(
                collection_name=table_collection,
                points=points
            )
            logger.info(f"Indexed {len(points)} tables for document {document_id}")
        
        return len(points)
    
    def _table_to_text(self, table: dict) -> str:
        """Convert table dict to searchable text representation."""
        parts = []
        
        # Add section title if available
        if table.get("section_title"):
            parts.append(f"Section: {table['section_title']}")
        
        # Add headers
        headers = table.get("headers", [])
        if headers:
            parts.append("Table headers: " + ", ".join(str(h) for h in headers))
        
        # Add markdown if available (most searchable)
        markdown = table.get("markdown_content") or table.get("markdown")
        if markdown:
            parts.append(markdown)
        
        return "\n".join(parts)[:2000]  # Limit length
    
    def search_images(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        category_ids: Optional[List[str]] = None
    ) -> List[dict]:
        """
        Search for images by embedding similarity.
        
        Args:
            query_embedding: CLIP embedding of query (text or image)
            top_k: Number of results
            document_ids: Optional filter by document IDs
            category_ids: Optional filter by category IDs
            
        Returns:
            List of image results with scores
        """
        if not self._initialized:
            self.initialize()
        
        if not self.qdrant_client:
            return []
        
        from qdrant_client.models import Filter, FieldCondition, MatchAny
        
        image_collection = f"{self.settings.qdrant_collection}_images"
        
        # Build filter conditions
        filter_conditions = []
        
        if document_ids:
            filter_conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=document_ids)
                )
            )
        
        if category_ids:
            filter_conditions.append(
                FieldCondition(
                    key="category_id",
                    match=MatchAny(any=category_ids)
                )
            )
        
        query_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        try:
            results = self.qdrant_client.query_points(
                collection_name=image_collection,
                query=query_embedding,
                limit=top_k,
                query_filter=query_filter
            )
            
            # Handle QueryResponse or list
            points = results.points if hasattr(results, "points") else results
            
            return [
                {
                    "image_id": r.payload.get("image_id"),
                    "document_id": r.payload.get("document_id"),
                    "page_number": r.payload.get("page_number"),
                    "section_title": r.payload.get("section_title"),
                    "caption": r.payload.get("caption"),
                    "image_path": r.payload.get("image_path", ""),
                    "score": r.score
                }
                for r in points
            ]
            
        except Exception as e:
            logger.error(f"Error searching images: {e}")
            return []
    
    def search_images_by_text(
        self,
        query_text: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        category_ids: Optional[List[str]] = None
    ) -> List[dict]:
        """
        Search for images using a text query.
        Uses BGE-VL to embed the text and search.
        
        Args:
            query_text: Text query
            top_k: Number of results
            document_ids: Optional filter by document IDs
            category_ids: Optional filter by category IDs
            
        Returns:
            List of image results
        """
        try:
            from app.services.image_embedder import get_image_embedder
            
            embedder = get_image_embedder()
            embedder.initialize()
            
            query_embedding = embedder.embed_text(query_text)
            if not query_embedding:
                return []
            
            return self.search_images(query_embedding, top_k, document_ids, category_ids)
            
        except Exception as e:
            logger.error(f"Error in text-to-image search: {e}")
            return []
    
    def search_images_by_image(
        self,
        image_data: str,  # Base64 encoded image
        text: Optional[str] = None,  # Optional combined text query
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        category_ids: Optional[List[str]] = None
    ) -> List[dict]:
        """
        Search for similar images using an image query.
        
        Args:
            image_data: Base64 encoded query image
            text: Optional text to combine with image query
            top_k: Number of results
            document_ids: Optional filter by document IDs
            category_ids: Optional filter by category IDs
            
        Returns:
            List of similar image results
        """
        try:
            from app.services.image_embedder import get_image_embedder
            
            embedder = get_image_embedder()
            embedder.initialize()
            
            # Get embedding for query image (optionally combined with text)
            query_embedding = embedder.embed_image(image_data, text)
            if not query_embedding:
                logger.warning("Failed to generate embedding for query image")
                return []
            
            return self.search_images(query_embedding, top_k, document_ids, category_ids)
            
        except Exception as e:
            logger.error(f"Error in image-to-image search: {e}")
            return []
    
    def delete_document_images(self, document_id: str) -> bool:
        """Delete all image vectors for a document."""
        if not self.qdrant_client:
            return False
        
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            
            image_collection = f"{self.settings.qdrant_collection}_images"
            
            self.qdrant_client.delete(
                collection_name=image_collection,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id)
                        )
                    ]
                )
            )
            logger.info(f"Deleted image vectors for document {document_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting document images: {e}")
            return False
    """
    Additional methods to add to indexer.py for table search.
    """

    def search_tables_by_text(
        self,
        query_text: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        category_ids: Optional[List[str]] = None
    ) -> List[dict]:
        """
        Search for tables using text query.
        
        Args:
            query_text: Search query
            top_k: Number of results
            document_ids: Optional filter by document IDs
            category_ids: Optional filter by category IDs
            
        Returns:
            List of table results with metadata
        """
        if not self._initialized:
            self.initialize()
        
        if not self.qdrant_client:
            return []
        
        from qdrant_client.models import Filter, FieldCondition, MatchAny
        
        table_collection = f"{self.settings.qdrant_collection}_tables"
        
        # Get query embedding
        query_embedding = self.embed_model.get_text_embedding(query_text)
        
        # Build filter
        filter_conditions = []
        
        if document_ids:
            filter_conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=document_ids)
                )
            )
        
        if category_ids:
            filter_conditions.append(
                FieldCondition(
                    key="category_id",
                    match=MatchAny(any=category_ids)
                )
            )
        
        query_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        try:
            results = self.qdrant_client.query_points(
                collection_name=table_collection,
                query=query_embedding,
                limit=top_k,
                query_filter=query_filter
            )
            
            # Handle QueryResponse or list
            points = results.points if hasattr(results, "points") else results
            
            return [
                {
                    "table_id": r.payload.get("table_id"),
                    "document_id": r.payload.get("document_id"),
                    "page_number": r.payload.get("page_number"),
                    "section_title": r.payload.get("section_title"),
                    "headers": r.payload.get("headers", []),
                    "row_count": r.payload.get("row_count", 0),
                    "markdown": r.payload.get("markdown", ""),
                    "score": r.score
                }
                for r in points
            ]
            
        except Exception as e:
            logger.error(f"Error searching tables: {e}")
            return []


# Global indexer instance
indexer = LlamaIndexer()


def get_indexer() -> LlamaIndexer:
    """Dependency for getting indexer."""
    return indexer

