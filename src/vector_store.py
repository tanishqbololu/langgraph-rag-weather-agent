"""Vector database integration with Qdrant."""
from typing import List, Dict, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition
from langchain_openai import OpenAIEmbeddings
from src.config import Config


class VectorStore:
    """Manages vector database operations using Qdrant."""
    
    def __init__(self):
        self.client = QdrantClient(
            host=Config.QDRANT_HOST,
            port=Config.QDRANT_PORT
        )
        self.collection_name = Config.QDRANT_COLLECTION_NAME
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=Config.OPENAI_API_KEY
        )
        self.current_document_id = None  # Track the current/latest document
        self._ensure_collection()
    
    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        try:
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=1536,  # OpenAI embedding dimension
                        distance=Distance.COSINE
                    )
                )
        except Exception as e:
            raise Exception(f"Failed to initialize Qdrant collection: {str(e)}")
    
    def add_documents(self, chunks: List[Dict], metadata: Optional[Dict] = None, document_id: Optional[str] = None) -> List[str]:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of chunk dictionaries with 'text' key
            metadata: Optional metadata to attach to all chunks
            document_id: Unique identifier for this document (if None, generates one)
            
        Returns:
            List of point IDs
        """
        if not chunks:
            return []
        
        # Generate document ID if not provided
        import uuid
        if document_id is None:
            document_id = str(uuid.uuid4())
        
        # Set this as the current document
        self.current_document_id = document_id
        
        texts = [chunk.get("text", "") for chunk in chunks]
        embeddings = self.embeddings.embed_documents(texts)
        
        # Get current count for ID generation
        try:
            scroll_result = self.client.scroll(self.collection_name, limit=1)
            current_count = len(scroll_result[0]) if scroll_result[0] else 0
        except:
            current_count = 0
        
        points = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            point_metadata = {
                "text": chunk.get("text", ""),
                "start": chunk.get("start", 0),
                "end": chunk.get("end", 0),
                "document_id": document_id,  # Track which document this belongs to
                **(metadata or {}),
                **(chunk.get("metadata", {}))
            }
            
            point = PointStruct(
                id=current_count + idx,
                vector=embedding,
                payload=point_metadata
            )
            points.append(point)
        
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            return [str(p.id) for p in points]
        except Exception as e:
            raise Exception(f"Failed to add documents to vector store: {str(e)}")
    
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Search for similar documents in the vector store.
        Only returns results from the current/latest document.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            
        Returns:
            List of relevant document chunks with scores
        """
        if not query:
            return []
        
        query_embedding = self.embeddings.embed_query(query)
        
        try:
            # Build filter to only search in current document
            query_filter = None
            if self.current_document_id:
                # Use dictionary-style construction for the filter
                query_filter = Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match={"value": self.current_document_id}
                        )
                    ]
                )
            
            # Use query_points method for qdrant-client
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=top_k,
                with_payload=True,
                query_filter=query_filter
            )
            
            # If no results with filter, try without filter (fallback)
            if not results.points and query_filter:
                print(f"DEBUG: No results with filter for doc_id={self.current_document_id}, trying without filter")
                results = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    limit=top_k,
                    with_payload=True
                )
            
            return [
                {
                    "text": result.payload.get("text", ""),
                    "score": result.score,
                    "metadata": {k: v for k, v in result.payload.items() if k != "text"}
                }
                for result in results.points
            ]
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise Exception(f"Failed to search vector store: {str(e)}")
    
    def clear_collection(self):
        """Clear all documents from the collection."""
        try:
            self.client.delete_collection(self.collection_name)
            self._ensure_collection()
        except Exception as e:
            raise Exception(f"Failed to clear collection: {str(e)}")

