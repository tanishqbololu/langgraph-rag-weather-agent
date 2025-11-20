"""Example usage of the Weather & PDF AI Pipeline."""
from src.main import Application
import os


def example_weather_query():
    """Example: Query weather information."""
    print("=" * 50)
    print("Example 1: Weather Query")
    print("=" * 50)
    
    app = Application()
    result = app.query("What's the weather in London?")
    
    print(f"\nQuery: What's the weather in London?")
    print(f"\nDecision: {result['decision']}")
    print(f"\nResponse:\n{result['response']}")
    print("\n" + "=" * 50 + "\n")


def example_pdf_query(pdf_path: str):
    """Example: Query PDF document."""
    if not os.path.exists(pdf_path):
        print(f"PDF file not found: {pdf_path}")
        return
    
    print("=" * 50)
    print("Example 2: PDF Query")
    print("=" * 50)
    
    app = Application(pdf_path=pdf_path)
    
    queries = [
        "What is this document about?",
        "Summarize the main points",
        "What are the key findings?"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        result = app.query(query)
        print(f"Decision: {result['decision']}")
        print(f"Response:\n{result['response']}\n")
        print("-" * 50)


def example_unknown_query():
    """Example: Query that doesn't match weather or PDF."""
    print("=" * 50)
    print("Example 3: Unknown Query")
    print("=" * 50)
    
    app = Application()
    result = app.query("Tell me a joke")
    
    print(f"\nQuery: Tell me a joke")
    print(f"\nDecision: {result['decision']}")
    print(f"\nResponse:\n{result['response']}")
    print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    # Example 1: Weather query
    example_weather_query()
    
    # Example 2: PDF query (uncomment and provide PDF path)
    # example_pdf_query("path/to/your/document.pdf")
    
    # Example 3: Unknown query
    example_unknown_query()

