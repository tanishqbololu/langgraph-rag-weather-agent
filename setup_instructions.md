# Setup Instructions

## Quick Start Guide

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Qdrant Setup

**Option A: Docker (Easiest)**
```bash
docker run -p 6333:6333 qdrant/qdrant
```

**Option B: Qdrant Cloud**
1. Sign up at https://cloud.qdrant.io
2. Create a free cluster
3. Get connection details from dashboard
4. Update `.env` with cloud host and API key

### 3. Environment Variables

Create a `.env` file:

```env
OPENAI_API_KEY=sk-...
OPENWEATHER_API_KEY=...
LANGSMITH_API_KEY=...  # Optional
LANGSMITH_PROJECT=weather-and-pdf-assignment
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

### 4. Run Tests

```bash
pytest tests/ -v
```

### 5. Run Streamlit App

```bash
streamlit run streamlit_app.py
```

## Getting API Keys

### OpenAI
1. Visit https://platform.openai.com
2. Sign up/Login
3. Go to API Keys section
4. Create new secret key
5. Copy and add to `.env`

### OpenWeatherMap
1. Visit https://openweathermap.org/api
2. Sign up for free account
3. Navigate to API keys
4. Copy default key or create new one
5. Add to `.env`

### LangSmith (Optional)
1. Visit https://smith.langchain.com
2. Sign up with GitHub/Google
3. Go to Settings → API Keys
4. Create new API key
5. Add to `.env`

## Verification

Test the setup:

```python
from src.config import Config
Config.validate()  # Should not raise error
```

