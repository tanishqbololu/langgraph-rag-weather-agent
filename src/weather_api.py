"""Weather API integration using OpenWeatherMap."""
import requests
from typing import Dict, Optional
from src.config import Config


class WeatherAPI:
    """Handles weather data fetching from OpenWeatherMap API."""
    
    def __init__(self):
        self.api_key = Config.OPENWEATHER_API_KEY
        self.base_url = Config.OPENWEATHER_BASE_URL
    
    def get_weather(self, city: str, units: str = "metric") -> Dict:
        """
        Fetch weather data for a given city.
        
        Args:
            city: Name of the city
            units: Temperature units (metric, imperial, kelvin)
            
        Returns:
            Dictionary containing weather data
        """
        if not self.api_key:
            raise ValueError("OpenWeatherMap API key is not configured")
        
        params = {
            "q": city,
            "appid": self.api_key,
            "units": units
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            # Format the response
            weather_info = {
                "city": data.get("name"),
                "country": data.get("sys", {}).get("country"),
                "temperature": data.get("main", {}).get("temp"),
                "feels_like": data.get("main", {}).get("feels_like"),
                "humidity": data.get("main", {}).get("humidity"),
                "pressure": data.get("main", {}).get("pressure"),
                "description": data.get("weather", [{}])[0].get("description", ""),
                "wind_speed": data.get("wind", {}).get("speed"),
                "units": units
            }
            
            return weather_info
        except requests.exceptions.RequestException as e:
            raise Exception(f"Failed to fetch weather data: {str(e)}")
    
    def format_weather_response(self, weather_data: Dict) -> str:
        """
        Format weather data into a readable string.
        
        Args:
            weather_data: Weather data dictionary
            
        Returns:
            Formatted string
        """
        if not weather_data:
            return "No weather data available."
        
        unit_symbol = "°C" if weather_data.get("units") == "metric" else "°F"
        
        return f"""Weather in {weather_data.get('city', 'Unknown')}, {weather_data.get('country', 'Unknown')}:
- Temperature: {weather_data.get('temperature')} {unit_symbol}
- Feels like: {weather_data.get('feels_like')} {unit_symbol}
- Description: {weather_data.get('description', 'N/A').title()}
- Humidity: {weather_data.get('humidity')}%
- Pressure: {weather_data.get('pressure')} hPa
- Wind Speed: {weather_data.get('wind_speed')} m/s"""

