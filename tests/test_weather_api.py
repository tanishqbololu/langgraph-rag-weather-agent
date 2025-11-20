"""Tests for weather API integration."""
import pytest
from unittest.mock import Mock, patch
from src.weather_api import WeatherAPI


class TestWeatherAPI:
    """Test cases for WeatherAPI."""
    
    def test_init(self):
        """Test WeatherAPI initialization."""
        api = WeatherAPI()
        assert api.api_key is not None
        assert api.base_url == "https://api.openweathermap.org/data/2.5/weather"
    
    @patch('src.weather_api.requests.get')
    def test_get_weather_success(self, mock_get):
        """Test successful weather data retrieval."""
        # Mock response
        mock_response = Mock()
        mock_response.json.return_value = {
            "name": "London",
            "sys": {"country": "GB"},
            "main": {
                "temp": 15.5,
                "feels_like": 14.2,
                "humidity": 65,
                "pressure": 1013
            },
            "weather": [{"description": "clear sky"}],
            "wind": {"speed": 3.2}
        }
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response
        
        api = WeatherAPI()
        result = api.get_weather("London")
        
        assert result["city"] == "London"
        assert result["temperature"] == 15.5
        assert result["description"] == "clear sky"
        mock_get.assert_called_once()
    
    @patch('src.weather_api.requests.get')
    def test_get_weather_failure(self, mock_get):
        """Test weather API failure handling."""
        mock_get.side_effect = Exception("Network error")
        
        api = WeatherAPI()
        with pytest.raises(Exception) as exc_info:
            api.get_weather("London")
        
        assert "Failed to fetch weather data" in str(exc_info.value)
    
    def test_format_weather_response(self):
        """Test weather response formatting."""
        api = WeatherAPI()
        weather_data = {
            "city": "London",
            "country": "GB",
            "temperature": 15.5,
            "feels_like": 14.2,
            "humidity": 65,
            "pressure": 1013,
            "description": "clear sky",
            "wind_speed": 3.2,
            "units": "metric"
        }
        
        formatted = api.format_weather_response(weather_data)
        
        assert "London" in formatted
        assert "15.5" in formatted
        assert "°C" in formatted
        assert "clear sky" in formatted

