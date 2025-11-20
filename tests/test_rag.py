"""Tests for RAG system."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.rag import RAGSystem


class TestRAGSystem:
    """Test cases for RAGSystem."""
    
    @patch('src.rag.ChatOpenAI')
    @patch('src.rag.VectorStore')
    def test_init(self, mock_vector_store, mock_llm):
        """Test RAGSystem initialization."""
        mock_store = Mock()
        mock_vector_store.return_value = mock_store
        
        rag = RAGSystem(mock_store)
        
        assert rag.vector_store is not None
        assert rag.llm is not None
    
    @patch('src.rag.ChatOpenAI')
    def test_query(self, mock_llm_class):
        """Test RAG query functionality."""
        # Setup mocks
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = [
            {
                "text": "Test context",
                "score": 0.9,
                "metadata": {}
            }
        ]
        
        mock_llm = Mock()
        mock_response = Mock()
        mock_response.content = "Test answer"
        mock_llm.invoke.return_value = mock_response
        mock_llm_class.return_value = mock_llm
        
        rag = RAGSystem(mock_vector_store)
        
        result = rag.query("test question")
        
        assert "answer" in result
        assert result["answer"] == "Test answer"
        assert len(result["context"]) > 0
        mock_vector_store.search.assert_called_once()
    
    @patch('src.rag.ChatOpenAI')
    def test_query_no_results(self, mock_llm_class):
        """Test RAG query with no retrieved results."""
        mock_vector_store = Mock()
        mock_vector_store.search.return_value = []
        
        mock_llm = Mock()
        mock_llm_class.return_value = mock_llm
        
        rag = RAGSystem(mock_vector_store)
        
        result = rag.query("test question")
        
        assert "answer" in result
        assert "couldn't find" in result["answer"].lower()
        assert len(result["context"]) == 0

