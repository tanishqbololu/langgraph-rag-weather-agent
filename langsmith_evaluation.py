"""LangSmith evaluation script for testing the pipeline."""
from src.main import Application
from src.evaluation import LangSmithEvaluator
from src.config import Config


def run_evaluation():
    """Run evaluation tests and log to LangSmith."""
    
    # Initialize components
    app = Application()
    evaluator = LangSmithEvaluator()
    
    # Test cases
    test_cases = [
        {
            "query": "What's the weather in London?",
            "expected_type": "weather",
            "description": "Weather query for London"
        },
        {
            "query": "Temperature in New York",
            "expected_type": "weather",
            "description": "Temperature query"
        },
        {
            "query": "What is this document about?",
            "expected_type": "pdf",
            "description": "PDF content question"
        },
        {
            "query": "Summarize the main points",
            "expected_type": "pdf",
            "description": "PDF summarization request"
        },
        {
            "query": "Tell me about the weather",
            "expected_type": "unknown",
            "description": "Ambiguous query"
        }
    ]
    
    print("Running LangSmith Evaluation...")
    print("=" * 60)
    
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest {i}/{len(test_cases)}: {test_case['description']}")
        print(f"Query: {test_case['query']}")
        
        try:
            # Process query
            result = app.query(test_case['query'])
            
            # Evaluate
            evaluation = evaluator.evaluate_response(
                query=test_case['query'],
                response=result['response'],
                expected_type=test_case['expected_type'],
                metadata={
                    "decision": result.get('decision'),
                    **result.get('metadata', {})
                }
            )
            
            # Log to LangSmith
            evaluator.log_run(
                inputs={"query": test_case['query']},
                outputs={
                    "response": result['response'],
                    "decision": result.get('decision'),
                    "evaluation": evaluation
                }
            )
            
            results.append({
                "test_case": test_case,
                "result": result,
                "evaluation": evaluation
            })
            
            print(f"✓ Decision: {result.get('decision')}")
            print(f"✓ Response length: {len(result['response'])} chars")
            print(f"✓ Has content: {evaluation['has_content']}")
            
        except Exception as e:
            print(f"✗ Error: {str(e)}")
            results.append({
                "test_case": test_case,
                "error": str(e)
            })
    
    print("\n" + "=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    
    successful = sum(1 for r in results if "error" not in r)
    print(f"Successful tests: {successful}/{len(test_cases)}")
    
    if Config.LANGSMITH_API_KEY:
        print(f"\nView results at: https://smith.langchain.com")
        print(f"Project: {Config.LANGSMITH_PROJECT}")
    else:
        print("\nNote: LangSmith API key not set. Results not logged.")
    
    return results


if __name__ == "__main__":
    run_evaluation()

