"""Main application entry point."""
import os
from src.config import Config
from src.weather_api import WeatherAPI
from src.pdf_processor import PDFProcessor
from src.vector_store import VectorStore
from src.rag import RAGSystem
from src.agent import WeatherPDFAgent
from src.evaluation import LangSmithEvaluator
from src.langsmith_helpers import traceable, LANGSMITH_AVAILABLE


class Application:
    """Main application class."""
    
    def __init__(self, pdf_path: str = None):
        """Initialize the application."""
        Config.validate()
        
        self.weather_api = WeatherAPI()
        self.pdf_processor = PDFProcessor()
        self.vector_store = VectorStore()
        self.rag_system = RAGSystem(self.vector_store)
        self.agent = WeatherPDFAgent(self.rag_system)
        self.evaluator = LangSmithEvaluator()
        
        # Process PDF if provided
        if pdf_path and os.path.exists(pdf_path):
            self.load_pdf(pdf_path)
    
    @traceable(name="load_pdf", project=Config.LANGSMITH_PROJECT)
    def load_pdf(self, pdf_path: str):
        """Load and process a PDF document."""
        print(f"Processing PDF: {pdf_path}")
        
        # Clear existing documents from vector store before loading new one
        print("Clearing previous documents from vector store...")
        self.vector_store.clear_collection()
        
        # Extract text
        text = self.pdf_processor.extract_text(pdf_path)
        print(f"Extracted {len(text)} characters from PDF")
        
        # Chunk text
        chunks = self.pdf_processor.chunk_text(text)
        print(f"Created {len(chunks)} chunks")
        
        # Generate document ID from file path and timestamp
        import os
        import time
        doc_id = f"{os.path.basename(pdf_path)}_{int(time.time())}"
        
        # Add to vector store with document ID
        metadata = {"source": pdf_path, "type": "pdf"}
        point_ids = self.vector_store.add_documents(chunks, metadata, document_id=doc_id)
        print(f"Added {len(point_ids)} chunks to vector store for document: {doc_id}")
        
        return point_ids
    
    @traceable(name="query", project=Config.LANGSMITH_PROJECT)
    def query(self, user_query: str) -> dict:
        """
        Process a user query through the agent.
        
        Args:
            user_query: User's query
            
        Returns:
            Response dictionary
        """
        result = self.agent.invoke(user_query)
        
        if LANGSMITH_AVAILABLE:
            # Evaluate and log to LangSmith
            evaluation = self.evaluator.evaluate_response(
                query=user_query,
                response=result["response"],
                expected_type=result.get("decision", "unknown"),
                metadata=result.get("metadata", {})
            )

            # Log the run
            self.evaluator.log_run(
                inputs={"query": user_query},
                outputs={
                    "response": result["response"],
                    "decision": result.get("decision"),
                    "evaluation": evaluation
                }
            )
        
        return result


def main():
    """Main function for CLI usage."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m src.main <query> [pdf_path]")
        sys.exit(1)
    
    query = sys.argv[1]
    pdf_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    app = Application(pdf_path=pdf_path)
    result = app.query(query)
    
    print("\n" + "="*50)
    print("RESPONSE:")
    print("="*50)
    print(result["response"])
    print("\n" + "="*50)
    print(f"Decision: {result['decision']}")
    print("="*50)


if __name__ == "__main__":
    main()

