"""Streamlit UI for Weather and PDF AI Pipeline."""
import streamlit as st
import os
import tempfile
from src.config import Config
from src.main import Application


# Page configuration
st.set_page_config(
    page_title="Weather & PDF AI Assistant",
    page_icon="🌤️",
    layout="wide"
)

# Initialize session state
if "app" not in st.session_state:
    st.session_state.app = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False


def initialize_app():
    """Initialize the application."""
    try:
        Config.validate()
        if st.session_state.app is None:
            st.session_state.app = Application()
        return True
    except ValueError as e:
        st.error(f"Configuration error: {str(e)}")
        st.info("Please set up your environment variables (OPENAI_API_KEY, OPENWEATHER_API_KEY)")
        return False


def main():
    """Main Streamlit application."""
    st.title("🌤️ Weather & PDF AI Assistant")
    st.markdown("Ask questions about weather or upload a PDF document to ask questions about it!")
    
    # Show model info
    if st.session_state.app and hasattr(st.session_state.app, 'rag_system'):
        try:
            model_name = st.session_state.app.rag_system.llm.model_name
            st.caption(f"🤖 Using model: **{model_name}** for RAG")
        except:
            pass
    
    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📄 PDF Document")
        uploaded_file = st.file_uploader(
            "Upload a PDF document",
            type=["pdf"],
            help="Upload a PDF file to enable question answering about its content"
        )
        
        if uploaded_file is not None:
            if not st.session_state.pdf_loaded or st.session_state.uploaded_file_name != uploaded_file.name:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_file_path = tmp_file.name
                
                # Initialize app and load PDF
                if initialize_app():
                    try:
                        with st.spinner("Processing PDF document..."):
                            st.session_state.app.load_pdf(tmp_file_path)
                            st.session_state.pdf_loaded = True
                            st.session_state.uploaded_file_name = uploaded_file.name
                            st.success(f"✅ PDF '{uploaded_file.name}' loaded successfully!")
                    except Exception as e:
                        st.error(f"Error processing PDF: {str(e)}")
                    finally:
                        # Clean up temp file
                        if os.path.exists(tmp_file_path):
                            os.unlink(tmp_file_path)
            else:
                st.info(f"📄 Using PDF: {uploaded_file.name}")
        
        st.markdown("---")
        st.markdown("### ℹ️ How to use:")
        st.markdown("""
        1. **Weather queries**: Ask about weather in any city
           - "What's the weather in Mumbai?"
           - "Temperature in New York?"
        
        2. **PDF queries**: Upload a PDF and ask questions
           - "What is this document about?"
           - "Summarize the main points"
        """)
    
    # Initialize app
    if not initialize_app():
        st.stop()
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show metadata if available
            if "metadata" in message and message["metadata"]:
                with st.expander("View Details"):
                    if message["metadata"].get("decision"):
                        st.write(f"**Decision:** {message['metadata']['decision']}")
                    if message["metadata"].get("weather_data"):
                        st.json(message["metadata"]["weather_data"])
                    if message["metadata"].get("rag_response"):
                        rag_data = message["metadata"]["rag_response"]
                        if rag_data.get("sources"):
                            st.write("**Sources:**")
                            for i, source in enumerate(rag_data["sources"], 1):
                                st.write(f"{i}. Score: {source.get('score', 0):.3f}")
                                st.write(f"   {source.get('text', '')[:200]}...")
    
    # Chat input
    if prompt := st.chat_input("Ask about weather or your PDF document..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get response from agent
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.app.query(prompt)
                    
                    # Display response
                    st.markdown(result["response"])
                    
                    # Add to messages
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["response"],
                        "metadata": {
                            "decision": result.get("decision"),
                            **result.get("metadata", {})
                        }
                    })
                    
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })


if __name__ == "__main__":
    main()

