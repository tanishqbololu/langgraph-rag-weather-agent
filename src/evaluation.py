"""LangSmith evaluation utilities."""
from typing import Dict, List, Optional
from src.config import Config
from src.langsmith_helpers import Client, traceable, LANGSMITH_AVAILABLE


class LangSmithEvaluator:
    """LangSmith evaluation and logging utilities."""
    
    def __init__(self):
        self.client = (
            Client(api_key=Config.LANGSMITH_API_KEY)
            if LANGSMITH_AVAILABLE and Config.LANGSMITH_API_KEY and Client
            else None
        )
        self.project = Config.LANGSMITH_PROJECT
    
    @traceable(name="evaluate_response", project=Config.LANGSMITH_PROJECT)
    def evaluate_response(
        self,
        query: str,
        response: str,
        expected_type: str,
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Evaluate and log a response to LangSmith.
        
        Args:
            query: User's query
            response: Generated response
            expected_type: Expected response type (weather/pdf/unknown)
            metadata: Additional metadata
            
        Returns:
            Evaluation results
        """
        evaluation = {
            "query": query,
            "response": response,
            "expected_type": expected_type,
            "response_length": len(response),
            "has_content": len(response.strip()) > 0,
            "metadata": metadata or {}
        }
        
        # Additional evaluation metrics
        if expected_type == "weather":
            evaluation["is_weather_response"] = any(
                keyword in response.lower()
                for keyword in ["temperature", "weather", "humidity", "wind", "°c", "°f"]
            )
        elif expected_type == "pdf":
            evaluation["is_pdf_response"] = len(response) > 50  # PDF responses should be substantial
        
        return evaluation
    
    def log_run(
        self,
        inputs: Dict,
        outputs: Dict,
        run_type: str = "chain"
    ):
        """
        Log a run to LangSmith.
        
        Args:
            inputs: Input dictionary
            outputs: Output dictionary
            run_type: Type of run (chain, llm, etc.)
        """
        if not self.client:
            return
        
        try:
            self.client.create_run(
                name="weather_pdf_agent",
                run_type=run_type,
                inputs=inputs,
                outputs=outputs,
                project_name=self.project
            )
        except Exception as e:
            print(f"Warning: Failed to log to LangSmith: {str(e)}")
    
    def create_dataset(self, examples: List[Dict], dataset_name: str = "weather_pdf_test"):
        """
        Create a test dataset in LangSmith.
        
        Args:
            examples: List of example dictionaries with 'inputs' and 'outputs'
            dataset_name: Name of the dataset
        """
        if not self.client:
            print("LangSmith client not available. Skipping dataset creation.")
            return
        
        try:
            dataset = self.client.create_dataset(
                dataset_name=dataset_name,
                description="Test dataset for weather and PDF queries"
            )
            
            for example in examples:
                self.client.create_example(
                    inputs=example["inputs"],
                    outputs=example["outputs"],
                    dataset_id=dataset.id
                )
            
            print(f"Created dataset '{dataset_name}' with {len(examples)} examples")
            return dataset
        except Exception as e:
            print(f"Warning: Failed to create dataset: {str(e)}")
            return None

