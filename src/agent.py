"""LangGraph agentic pipeline implementation."""
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from src.weather_api import WeatherAPI
from src.rag import RAGSystem
from src.config import Config


class AgentState(TypedDict):
    """State schema for the LangGraph agent."""
    messages: Annotated[list, "append"]
    query: str
    decision: Literal["weather", "pdf", "unknown"]
    weather_data: dict
    rag_response: dict
    final_response: str


class WeatherPDFAgent:
    """LangGraph agent that decides between weather API and PDF RAG."""
    
    def __init__(self, rag_system: RAGSystem):
        self.weather_api = WeatherAPI()
        self.rag_system = rag_system
        self.llm = ChatOpenAI(
            openai_api_key=Config.OPENAI_API_KEY,
            model_name=Config.OPENAI_MODEL,
            temperature=0.0  # Lower temperature for decision making
        )
        self.graph = self._build_graph()
    
    def _has_pdf_loaded(self) -> bool:
        """Check if a PDF document is loaded in the vector store."""
        try:
            # Check if vector store has a current document
            return self.rag_system.vector_store.current_document_id is not None
        except:
            return False
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state graph."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("classify", self._classify_query)
        workflow.add_node("weather", self._handle_weather)
        workflow.add_node("pdf", self._handle_pdf)
        workflow.add_node("respond", self._generate_response)
        
        # Set entry point
        workflow.set_entry_point("classify")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "classify",
            self._route_decision,
            {
                "weather": "weather",
                "pdf": "pdf",
                "unknown": "respond"
            }
        )
        
        # Add edges
        workflow.add_edge("weather", "respond")
        workflow.add_edge("pdf", "respond")
        workflow.add_edge("respond", END)
        
        return workflow.compile()
    
    def _classify_query(self, state: AgentState) -> AgentState:
        """Classify the query to determine if it's weather or PDF related."""
        query = state["query"]
        
        # Check if PDF is loaded - if yes, default to PDF unless clearly weather
        has_pdf = self._has_pdf_loaded()
        
        # Simple keyword-based pre-classification
        query_lower = query.lower()
        weather_keywords = ["weather", "temperature", "forecast", "climate", "rain", "snow", "wind", "humidity", "°c", "°f", "degrees"]
        is_weather_query = any(keyword in query_lower for keyword in weather_keywords)
        
        # If it's clearly weather, route to weather
        if is_weather_query:
            state["decision"] = "weather"
            return state
        
        # If PDF is loaded and it's not clearly weather, default to PDF
        if has_pdf:
            state["decision"] = "pdf"
            return state
        
        # Otherwise, use LLM classification
        classification_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a query classifier. Analyze the user's query and determine if it's asking about:
1. Weather information (current weather, temperature, forecast, etc.) - respond with "weather"
2. Information from PDF documents, assignments, documents, content, questions about text - respond with "pdf"
3. Neither or unclear - respond with "unknown"

IMPORTANT: If the query asks about "assignment", "requirements", "document", "content", "what is", "explain", "summarize" - classify as "pdf".

Respond with ONLY one word: "weather", "pdf", or "unknown"."""),
            HumanMessage(content=f"Query: {query}")
        ])
        
        try:
            messages = classification_prompt.format_messages(query=query)
            response = self.llm.invoke(messages)
            decision = response.content.strip().lower()
            
            # Validate decision
            if decision not in ["weather", "pdf", "unknown"]:
                decision = "pdf" if has_pdf else "unknown"  # Default to PDF if loaded
            
            state["decision"] = decision
            return state
        except Exception as e:
            # Default to PDF if loaded, otherwise unknown
            state["decision"] = "pdf" if has_pdf else "unknown"
            return state
    
    def _route_decision(self, state: AgentState) -> str:
        """Route based on classification decision."""
        return state.get("decision", "unknown")
    
    def _handle_weather(self, state: AgentState) -> AgentState:
        """Handle weather-related queries."""
        query = state["query"]
        
        # Extract city name from query (simple extraction)
        # In production, use NER or more sophisticated extraction
        city = self._extract_city(query)
        
        if not city:
            state["weather_data"] = {
                "error": "Could not determine which city you're asking about. Please specify a city name."
            }
        else:
            try:
                weather_data = self.weather_api.get_weather(city)
                state["weather_data"] = weather_data
            except Exception as e:
                state["weather_data"] = {
                    "error": f"Failed to fetch weather data: {str(e)}"
                }
        
        return state
    
    def _extract_city(self, query: str) -> str:
        """Extract city name from query (simple implementation)."""
        import re
        
        # Common weather-related phrases
        weather_keywords = ["weather in", "weather at", "temperature in", "temperature at", 
                           "forecast for", "forecast in", "climate in"]
        
        query_lower = query.lower()
        
        for keyword in weather_keywords:
            if keyword in query_lower:
                # Extract text after keyword
                parts = query_lower.split(keyword, 1)
                if len(parts) > 1:
                    # Get text after keyword and clean it
                    city_text = parts[1].strip()
                    # Remove question marks, exclamation marks, and other punctuation
                    city_text = re.sub(r'[?!.,;:]', '', city_text)
                    # Get first word after keyword
                    city = city_text.split()[0] if city_text.split() else ""
                    if city:
                        return city.title()
        
        # If no keyword found, try to extract potential city names
        # This is a simple heuristic - in production, use NER
        words = query.split()
        # Common city indicators
        if len(words) > 1:
            # Check if any word could be a city (capitalized, not a common word)
            common_words = {"the", "what", "is", "how", "tell", "me", "about", "current", "today"}
            for word in words:
                # Clean the word of punctuation
                clean_word = re.sub(r'[?!.,;:]', '', word)
                if clean_word.lower() not in common_words and clean_word and clean_word[0].isupper():
                    return clean_word
        
        return ""
    
    def _handle_pdf(self, state: AgentState) -> AgentState:
        """Handle PDF-related queries using RAG."""
        query = state["query"]
        
        # Check if PDF is actually loaded
        if not self._has_pdf_loaded():
            state["rag_response"] = {
                "answer": "No PDF document has been loaded. Please upload a PDF document first using the sidebar.",
                "context": [],
                "sources": []
            }
            return state
        
        try:
            rag_response = self.rag_system.query(query)
            
            # Validate response
            if not rag_response.get("answer") or len(rag_response.get("answer", "").strip()) < 10:
                state["rag_response"] = {
                    "answer": "I found relevant information in the document but encountered an issue generating a response. Please try rephrasing your question.",
                    "context": rag_response.get("context", []),
                    "sources": rag_response.get("sources", [])
                }
            else:
                state["rag_response"] = rag_response
        except Exception as e:
            error_msg = str(e)
            state["rag_response"] = {
                "answer": f"Error processing PDF query: {error_msg}\n\nPlease make sure the PDF was loaded correctly and try again.",
                "context": [],
                "sources": []
            }
        
        return state
    
    def _generate_response(self, state: AgentState) -> AgentState:
        """Generate final response based on the decision and data."""
        decision = state.get("decision", "unknown")
        
        if decision == "weather":
            weather_data = state.get("weather_data", {})
            if "error" in weather_data:
                response = weather_data["error"]
            else:
                response = self.weather_api.format_weather_response(weather_data)
        
        elif decision == "pdf":
            rag_response = state.get("rag_response", {})
            answer = rag_response.get("answer", "")
            
            if not answer or len(answer.strip()) < 10:
                # If no answer, check if we have context
                sources = rag_response.get("sources", [])
                if sources:
                    response = f"I found relevant information but had trouble generating a response. Here's what I found:\n\n{sources[0].get('text', '')[:500]}..."
                else:
                    response = "I couldn't find relevant information in the PDF document to answer your question. Please try rephrasing or ask a different question."
            else:
                response = answer
        
        else:
            # If unknown but PDF is loaded, suggest trying PDF
            if self._has_pdf_loaded():
                response = "I'm not sure how to help with that. If you're asking about the uploaded PDF document, please try rephrasing your question. Otherwise, ask about weather in a specific city."
            else:
                response = "I'm not sure how to help with that. Please ask about weather in a specific city or upload a PDF document and ask questions about it."
        
        state["final_response"] = response
        return state
    
    def invoke(self, query: str) -> dict:
        """
        Process a query through the agent pipeline.
        
        Args:
            query: User's query
            
        Returns:
            Dictionary with response and metadata
        """
        initial_state = {
            "messages": [],
            "query": query,
            "decision": "unknown",
            "weather_data": {},
            "rag_response": {},
            "final_response": ""
        }
        
        final_state = self.graph.invoke(initial_state)
        
        return {
            "response": final_state.get("final_response", ""),
            "decision": final_state.get("decision", "unknown"),
            "metadata": {
                "weather_data": final_state.get("weather_data", {}),
                "rag_response": final_state.get("rag_response", {})
            }
        }

