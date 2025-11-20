"""Tests for vector store integration."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.vector_store import VectorStore


class TestVectorStore:
    """Test cases for VectorStore."""
    
    @patch('src.vector_store.QdrantClient')
    @patch('src.vector_store.OpenAIEmbeddings')
    def test_init(self, mock_embeddings, mock_client):
        """Test VectorStore initialization."""
        mock_client_instance = Mock()
        mock_client_instance.get_collections.return_value = Mock(collections=[])
        mock_client.return_value = mock_client_instance
        
        store = VectorStore()
        
        assert store.client is not None
        assert store.collection_name == "pdf_documents"
    
    @patch('src.vector_store.QdrantClient')
    @patch('src.vector_store.OpenAIEmbeddings')
    def test_add_documents(self, mock_embeddings_class, mock_client):
        """Test adding documents to vector store."""
        # Setup mocks
        mock_client_instance = Mock()
        mock_client_instance.get_collections.return_value = Mock(collections=[])
        mock_client_instance.scroll.return_value = ([], None)
        mock_client_instance.upsert = Mock()
        mock_client.return_value = mock_client_instance
        
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [[0.1] * 1536, [0.2] * 1536]
        mock_embeddings_class.return_value = mock_embeddings
        
        store = VectorStore()
        
        chunks = [
            {"text": "First chunk", "start": 0, "end": 100},
            {"text": "Second chunk", "start": 100, "end": 200}
        ]
        
        point_ids = store.add_documents(chunks)
        
        assert len(point_ids) == 2
        mock_client_instance.upsert.assert_called_once()
    
    @patch('src.vector_store.QdrantClient')
    @patch('src.vector_store.OpenAIEmbeddings')
    def test_search(self, mock_embeddings_class, mock_client):
        """Test searching vector store."""
        # Setup mocks
        mock_client_instance = Mock()
        mock_client_instance.get_collections.return_value = Mock(collections=[])
        
        mock_search_result = Mock()
        mock_search_result.payload = {"text": "Test text", "start": 0, "end": 100}
        mock_search_result.score = 0.95
        mock_client_instance.search.return_value = [mock_search_result]
        mock_client.return_value = mock_client_instance
        
        mock_embeddings = Mock()
        mock_embeddings.embed_query.return_value = [0.1] * 1536
        mock_embeddings_class.return_value = mock_embeddings
        
        store = VectorStore()
        
        results = store.search("test query", top_k=3)
        
        assert len(results) == 1
        assert results[0]["text"] == "Test text"
        assert results[0]["score"] == 0.95

