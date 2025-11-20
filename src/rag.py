"""RAG (Retrieval-Augmented Generation) implementation."""
from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from src.vector_store import VectorStore
from src.config import Config


class RAGSystem:
    """Retrieval-Augmented Generation system for PDF question answering."""
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.llm = ChatOpenAI(
            openai_api_key=Config.OPENAI_API_KEY,
            model_name=Config.OPENAI_MODEL,
            temperature=0.3  # Lower temperature for more consistent, factual responses
        )
        self._setup_prompt()
    
    def _setup_prompt(self):
        """Setup the RAG prompt template."""
        self.prompt_template = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are an expert assistant that answers questions using ONLY the context provided below from a PDF document.

CRITICAL INSTRUCTIONS - YOU MUST ANSWER:
1. The context IS PROVIDED below - you MUST use it to answer the question
2. NEVER refuse to answer - you MUST provide an answer based on the context
3. NEVER say "I cannot assist", "I'm sorry but I cannot", "I cannot help", or refuse to help
4. ALWAYS extract and synthesize information from the context to answer the question
5. If asked to summarize, provide a CLEAN, WELL-ORGANIZED summary - do NOT copy raw chunks
6. Write in your own words, synthesizing the information from the context
7. Provide a direct, complete, well-formatted answer based on the context provided
8. For summaries: organize information logically, remove redundancy, create coherent paragraphs
9. Be 100% relevant and factual based on the context

YOU MUST PROVIDE AN ANSWER - DO NOT REFUSE. Use the context below to answer the question."""),
            HumanMessage(content="""CONTEXT FROM PDF DOCUMENT (USE THIS TO ANSWER):

{context}

QUESTION: {question}

Provide a clear, well-formatted answer or summary based on the context above. Synthesize the information - do not copy raw chunks:""")
        ])
    
    def query(self, question: str, top_k: int = 5) -> Dict:
        """
        Answer a question using RAG.
        
        Args:
            question: User's question
            top_k: Number of relevant chunks to retrieve (increased default for better context)
            
        Returns:
            Dictionary with answer and retrieved context
        """
        # Retrieve relevant chunks - increase top_k for better context
        print(f"DEBUG RAG: Searching for question: {question}")
        print(f"DEBUG RAG: Current document ID: {self.vector_store.current_document_id}")
        
        try:
            retrieved_chunks = self.vector_store.search(question, top_k=top_k)
            print(f"DEBUG RAG: Retrieved {len(retrieved_chunks)} chunks")
            if retrieved_chunks:
                print(f"DEBUG RAG: First chunk preview: {retrieved_chunks[0].get('text', '')[:100]}...")
        except Exception as e:
            print(f"DEBUG RAG: Search error: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                "answer": f"Error searching the document: {str(e)}. Please make sure the PDF was loaded correctly.",
                "context": [],
                "sources": []
            }
        
        if not retrieved_chunks:
            # Check if vector store has any documents
            if self.vector_store.current_document_id is None:
                print("DEBUG RAG: No document ID - PDF not loaded")
                return {
                    "answer": "No PDF document has been loaded. Please upload a PDF document first.",
                    "context": [],
                    "sources": []
                }
            print("DEBUG RAG: No chunks retrieved but document ID exists - search returned empty")
            return {
                "answer": "I couldn't find any relevant information in the PDF document to answer your question. Please try rephrasing your question or asking about different aspects of the document.",
                "context": [],
                "sources": []
            }
        
        # Build context from retrieved chunks with clean formatting (no chunk markers)
        context_parts = []
        sources = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            chunk_text = chunk["text"].strip()
            if chunk_text:  # Only add non-empty chunks
                # Store clean text without markers for LLM
                context_parts.append(chunk_text)
                sources.append({
                    "text": chunk_text[:300] + "..." if len(chunk_text) > 300 else chunk_text,
                    "score": chunk["score"],
                    "metadata": chunk.get("metadata", {})
                })
        
        if not context_parts:
            return {
                "answer": "The retrieved context was empty. Please try rephrasing your question.",
                "context": [],
                "sources": []
            }
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Validate context is not empty
        if not context or len(context.strip()) < 10:
            return {
                "answer": "Error: Retrieved context was empty. Please try rephrasing your question.",
                "context": context_parts,
                "sources": sources
            }
        
        # Generate answer using LLM
        try:
            messages = self.prompt_template.format_messages(
                context=context,
                question=question
            )
            
            # Debug: Print first 200 chars of context to verify it's being sent
            print(f"DEBUG: Sending context (first 200 chars): {context[:200]}...")
            print(f"DEBUG: Question: {question}")
            
            response = self.llm.invoke(messages)
            
            # Extract answer content
            if hasattr(response, 'content'):
                answer = response.content.strip()
            elif isinstance(response, str):
                answer = response.strip()
            else:
                answer = str(response).strip()
            
            print(f"DEBUG: LLM response (first 200 chars): {answer[:200]}...")
            
            # Check for problematic responses and replace them
            problematic_phrases = [
                "i'm sorry, but it seems",
                "i'm sorry, but i cannot assist",
                "i cannot assist",
                "i'm sorry, but i cannot",
                "i cannot help",
                "no relevant context",
                "no context provided",
                "context is missing",
                "please provide the context",
                "i don't have access to",
                "i'm ready to help",
                "what is your question",
                "how can i help"
            ]
            
            answer_lower = answer.lower()
            
            # Check if answer is just repeating context chunks or contains chunk markers
            contains_chunk_markers = "[Chunk" in answer or answer.startswith("Page 1:") or "Page 1:" in answer[:100]
            is_raw_context = answer.startswith("Based on the document:") and len(answer) < 500
            
            if contains_chunk_markers or is_raw_context:
                # LLM just returned context - regenerate with more explicit instruction
                print("DEBUG: LLM returned raw context, regenerating with explicit synthesis instruction")
                
                # Determine if it's a summary request
                is_summary = any(word in question.lower() for word in ["summarize", "summary", "summarise", "overview", "brief"])
                
                if is_summary:
                    instruction = "Provide a comprehensive summary that synthesizes all the key information from the document. Organize it into clear sections. Do NOT copy text verbatim - synthesize and summarize."
                else:
                    instruction = "Provide a clear, well-formatted answer that synthesizes the information from the context. Do NOT copy chunks verbatim - write in your own words."
                
                summary_prompt = ChatPromptTemplate.from_messages([
                    SystemMessage(content=f"""You are an expert assistant. {instruction}

CRITICAL RULES:
- Synthesize and organize the information
- Write in your own words
- Create coherent, well-structured paragraphs
- Remove any chunk markers or page numbers
- Focus on answering the user's question clearly"""),
                    HumanMessage(content="""Information from PDF document:
{context}

User Question: {question}

Provide your answer or summary:""")
                ])
                
                messages = summary_prompt.format_messages(
                    context=context,
                    question=question
                )
                response = self.llm.invoke(messages)
                if hasattr(response, 'content'):
                    answer = response.content.strip()
                else:
                    answer = str(response).strip()
                print(f"DEBUG: Regenerated answer (first 200 chars): {answer[:200]}...")
            
            # Check for problematic phrases (including refusal to answer)
            if any(phrase in answer_lower for phrase in problematic_phrases):
                # LLM gave a bad response or refused - try one more time with different prompt
                print("DEBUG: LLM gave problematic response or refused, trying alternative prompt")
                simple_prompt = f"""You are a helpful assistant. Answer this question using the information provided below. You MUST provide an answer - do not refuse.

Question: {question}

Information from PDF document:
{context[:2000]}

Provide a direct answer based on the information above:"""
                try:
                    simple_response = self.llm.invoke([HumanMessage(content=simple_prompt)])
                    if hasattr(simple_response, 'content'):
                        new_answer = simple_response.content.strip()
                        # Check if it still refused
                        if new_answer and not any(phrase in new_answer.lower() for phrase in problematic_phrases):
                            answer = new_answer
                            print("DEBUG: Alternative prompt worked")
                        else:
                            print("DEBUG: Alternative prompt also failed, using context extraction")
                    else:
                        print("DEBUG: Alternative prompt failed, using context extraction")
                except Exception as e:
                    print(f"DEBUG: Alternative prompt error: {str(e)}, using context extraction")
                
                # If still problematic, extract answer directly from context
                if any(phrase in answer.lower() for phrase in problematic_phrases):
                    print("DEBUG: Extracting answer directly from context as final fallback")
                    # Create a simple answer from context
                    if "summar" in question.lower() or "bullet" in question.lower():
                        # For summary requests, create bullet points
                        key_points = []
                        for chunk in context_parts[:5]:
                            # Extract sentences from chunk
                            sentences = chunk.split('.')[:2]  # First 2 sentences per chunk
                            key_points.extend([s.strip() for s in sentences if len(s.strip()) > 20])
                        answer = "\n".join([f"• {point}" for point in key_points[:5]])
                    else:
                        # For other questions, use first relevant chunk
                        answer = f"Based on the document:\n\n{context_parts[0][:800] if context_parts else 'No information available'}..."
            
            # Final validation - ensure answer is meaningful and doesn't contain chunk markers
            if not answer or len(answer.strip()) < 20 or "[Chunk" in answer:
                # Last resort: create a simple summary from context
                print("DEBUG: Creating fallback summary from context")
                # Context parts are already clean (no chunk markers)
                summary_text = " ".join([chunk.strip() for chunk in context_parts[:3]])
                # Create a simple summary
                answer = f"Summary:\n\n{summary_text[:1000]}..."
            
            return {
                "answer": answer,
                "context": context_parts,
                "sources": sources
            }
        except Exception as e:
            # Fallback: return first chunk if LLM fails
            error_msg = f"Error generating response: {str(e)}"
            return {
                "answer": f"{error_msg}\n\nRelevant context found:\n{context_parts[0][:500] if context_parts else 'No context available'}...",
                "context": context_parts,
                "sources": sources
            }

