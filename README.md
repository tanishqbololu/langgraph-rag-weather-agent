# Weather & PDF AI Pipeline

A comprehensive AI pipeline built with LangChain, LangGraph, and LangSmith that demonstrates embeddings, vector databases, RAG (Retrieval-Augmented Generation), and clean coding practices.

## Features

- **Weather API Integration**: Fetch real-time weather data using OpenWeatherMap API
- **PDF Question Answering**: Answer questions from PDF documents using RAG
- **Intelligent Routing**: LangGraph agent automatically decides whether to use weather API or PDF RAG
- **Vector Database**: Qdrant integration for storing and retrieving document embeddings
- **LangSmith Integration**: Comprehensive evaluation and logging of LLM responses
- **Streamlit UI**: User-friendly chat interface for interacting with the system
- **Comprehensive Testing**: Unit tests for all major components

## Architecture

```
User Query
    ↓
LangGraph Agent (Decision Node)
    ↓
    ├─→ Weather API (OpenWeatherMap)
    │       ↓
    │   Weather Data
    │
    └─→ PDF RAG System
            ↓
        Vector Store (Qdrant)
            ↓
        LLM (OpenAI)
            ↓
        Response
```

## Prerequisites

- Python 3.8 or higher
- OpenAI API key
- OpenWeatherMap API key
- Qdrant server (can run locally or use cloud)
- LangSmith API key (optional but recommended)

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/tanishqbololu/langgraph-rag-weather-agent.git
   cd weather_and_pdf
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Qdrant**

   Option A: Using Docker (Recommended)
   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```

   Option B: Using Qdrant Cloud
   - Sign up at https://cloud.qdrant.io
   - Create a cluster and get connection details
   - Update `QDRANT_HOST` and `QDRANT_PORT` in `.env`

5. **Configure environment variables**

   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   OPENWEATHER_API_KEY=your_openweather_api_key_here
   LANGSMITH_API_KEY=your_langsmith_api_key_here
   LANGSMITH_PROJECT=weather-and-pdf-assignment
   QDRANT_HOST=localhost
   QDRANT_PORT=6333
   ```

## Usage

### Streamlit UI (Recommended)

Launch the Streamlit application:

```bash
streamlit run streamlit_app.py
```

The application will open in your browser. You can:
- Upload a PDF document
- Ask weather-related questions (e.g., "What's the weather in London?")
- Ask questions about the uploaded PDF document

### Command Line Interface

1. **Process a PDF and query it:**
   ```bash
   python -m src.main "What is this document about?" path/to/document.pdf
   ```

2. **Query weather:**
   ```bash
   python -m src.main "What's the weather in New York?"
   ```

### Programmatic Usage

```python
from src.main import Application

# Initialize application
app = Application(pdf_path="document.pdf")

# Query the system
result = app.query("What's the weather in London?")
print(result["response"])
```

## Project Structure

```
weather_and_pdf/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration management
│   ├── weather_api.py          # OpenWeatherMap API integration
│   ├── pdf_processor.py        # PDF text extraction and chunking
│   ├── vector_store.py         # Qdrant vector database integration
│   ├── rag.py                  # RAG system implementation
│   ├── agent.py                # LangGraph agentic pipeline
│   ├── evaluation.py           # LangSmith evaluation utilities
│   └── main.py                 # Main application entry point
├── tests/
│   ├── __init__.py
│   ├── test_weather_api.py
│   ├── test_pdf_processor.py
│   ├── test_vector_store.py
│   ├── test_rag.py
│   └── test_agent.py
├── streamlit_app.py            # Streamlit UI
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

## Testing

Run all tests:

```bash
pytest tests/ -v
```

Run specific test file:

```bash
pytest tests/test_weather_api.py -v
```

## LangSmith Integration

The application is integrated with LangSmith for:
- **Tracing**: All LLM calls and agent operations are traced
- **Evaluation**: Response quality and correctness evaluation
- **Logging**: Comprehensive logging of all operations

### Viewing LangSmith Logs

1. Sign up/login at https://smith.langchain.com
2. Navigate to your project (default: `weather-and-pdf-assignment`)
3. View traces, evaluations, and metrics

### Creating Test Datasets

You can create test datasets in LangSmith for evaluation:

```python
from src.evaluation import LangSmithEvaluator

evaluator = LangSmithEvaluator()
examples = [
    {
        "inputs": {"query": "What's the weather in London?"},
        "outputs": {"expected_type": "weather"}
    },
    {
        "inputs": {"query": "What is this document about?"},
        "outputs": {"expected_type": "pdf"}
    }
]
evaluator.create_dataset(examples, "weather_pdf_test")
```

## Implementation Details

### LangGraph Agent

The agent uses a state graph with the following nodes:
1. **Classify**: Determines if query is weather or PDF related
2. **Weather**: Fetches weather data from OpenWeatherMap
3. **PDF**: Retrieves relevant information using RAG
4. **Respond**: Generates final response using LLM

### RAG System

- PDFs are processed and chunked into manageable pieces
- Chunks are embedded using OpenAI embeddings
- Embeddings are stored in Qdrant vector database
- Queries are embedded and matched against stored vectors
- Top-k relevant chunks are retrieved and used as context for LLM

### Vector Database

- Uses Qdrant for efficient similarity search
- OpenAI embeddings (1536 dimensions)
- Cosine similarity for matching
- Metadata stored with each vector for traceability

## API Keys Setup

### OpenAI API Key
1. Go to https://platform.openai.com/api-keys
2. Create a new API key
3. Add to `.env` as `OPENAI_API_KEY`

### OpenWeatherMap API Key
1. Sign up at https://openweathermap.org/api
2. Get your free API key
3. Add to `.env` as `OPENWEATHER_API_KEY`

### LangSmith API Key (Optional)
1. Sign up at https://smith.langchain.com
2. Go to Settings → API Keys
3. Create a new API key
4. Add to `.env` as `LANGSMITH_API_KEY`

## Troubleshooting

### Qdrant Connection Issues
- Ensure Qdrant is running: `docker ps` (if using Docker)
- Check `QDRANT_HOST` and `QDRANT_PORT` in `.env`
- For cloud Qdrant, ensure you have the correct host and API key

### API Key Errors
- Verify all API keys are set in `.env`
- Check that keys are valid and have sufficient credits/quota

### PDF Processing Issues
- Ensure PDF file is not corrupted
- Check file path is correct
- Verify PDF is not password-protected

## Future Enhancements

- Support for multiple PDF documents
- Conversation history and context
- Advanced city extraction using NER
- Support for other document formats (DOCX, TXT)
- Custom evaluation metrics
- Batch processing capabilities

## License

This project is created for educational and demonstration purposes.

## Author

AI Engineer Assignment - Weather & PDF AI Pipeline

