"""Tests for LangGraph agent."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.agent import WeatherPDFAgent, AgentState


class TestWeatherPDFAgent:
    """Test cases for WeatherPDFAgent."""
    
    @patch('src.agent.ChatOpenAI')
    @patch('src.agent.RAGSystem')
    def test_init(self, mock_rag, mock_llm):
        """Test agent initialization."""
        mock_rag_system = Mock()
        mock_rag.return_value = mock_rag_system
        
        agent = WeatherPDFAgent(mock_rag_system)
        
        assert agent.weather_api is not None
        assert agent.rag_system is not None
        assert agent.graph is not None
    
    def test_extract_city(self):
        """Test city extraction from query."""
        mock_rag = Mock()
        agent = WeatherPDFAgent(mock_rag)
        
        # Test with "weather in" pattern
        city = agent._extract_city("What's the weather in London?")
        assert city == "London"
        
        # Test with "temperature in" pattern
        city = agent._extract_city("temperature in Paris")
        assert city == "Paris"
        
        # Test with no clear pattern
        city = agent._extract_city("Tell me about the weather")
        # Should return empty or some extracted value
        assert isinstance(city, str)

