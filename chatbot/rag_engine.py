import google.generativeai as genai
from openai import OpenAI
from embeddings.vector_store import VectorStore

class RAGEngine:
    """
    Retrieval-Augmented Generation (RAG) Orchestrator.
    Combines vector search context with LLMs to generate highly accurate
    and page-cited answers from PDF documents.
    """
    
    @staticmethod
    def construct_prompt(query: str, retrieved_chunks: list[dict]) -> str:
        """
        Structures a highly optimized prompt injects retrieved text chunks and page metadata
        into the instruction template for strict, factual, and page-cited generation.
        """
        context_str = ""
        for i, chunk in enumerate(retrieved_chunks):
            page_num = chunk.get("page", "Unknown")
            score = chunk.get("score", 0.0)
            context_str += f"\n--- [CHUNK {i+1} | Source: Page {page_num} | Relevance: {score:.2f}] ---\n"
            context_str += f"{chunk['text']}\n"
            
        prompt = f"""You are an advanced, analytical AI PDF Chatbot assistant designed to answer user inquiries strictly using the provided document context chunks.

INSTRUCTIONS:
1. Formulate your answer based ONLY on the provided context sections below.
2. Incorporate precise citation coordinates. Always cite the source page numbers when referencing facts (e.g. "[Page 3]", "[Pages 2-4]").
3. If the provided context is completely insufficient or unrelated to answer the query, state clearly that you cannot find the answer in the document, but still offer a helpful brief response based on what is available.
4. Keep your tone professional, structured, objective, and clear.

CONTEXT SECTIONS EXTRACTED FROM THE PDF:
=========================================
{context_str}
=========================================

USER QUESTION: 
{query}

AI CITED ANSWER:"""
        return prompt

    @classmethod
    def query(cls, query: str, pdf_id: int, api_key: str = None, provider: str = "gemini", top_k: int = 4) -> tuple[str, list[dict]]:
        """
        Coordinates the full RAG pipeline:
        1. Loads the Vector Index for the PDF.
        2. Retrieves the top_k matching text chunks.
        3. Formulates a context-rich prompt.
        4. Calls the selected LLM provider (Gemini or OpenAI).
        5. Returns the generated answer and the source chunks.
        """
        # Initialize and load the vector store index
        store = VectorStore(pdf_id)
        if not store.load():
            return "Error: Could not find or load the vector index for this document. Please re-upload or re-process the PDF.", []
            
        # 1. Similarity Search
        retrieved_chunks = store.search(query, top_k=top_k, api_key=api_key, provider=provider)
        if not retrieved_chunks:
            return "This document appears to be empty or has no readable text chunks.", []
            
        # 2. Key Check & Generation Fallback
        if not api_key or not api_key.strip():
            # If no API key, execute a highly intelligent, interactive mock response listing matching chunks.
            # This allows full exploration of the app layout and search engine even without a live API key!
            fallback_ans = f"🔑 **API Key Not Detected (Offline Simulation Mode)**\n\n" \
                           f"The vector index successfully retrieved the **top {len(retrieved_chunks)} relevant sections** from this PDF. " \
                           f"To get a fully synthesized AI response, please input a valid Gemini or OpenAI API Key in the sidebar.\n\n" \
                           f"### 🔍 Local Semantic Search Matches:\n"
            
            for i, chunk in enumerate(retrieved_chunks):
                fallback_ans += f"- **[Page {chunk['page']}]** (Score: {chunk.get('score', 0.0):.2f})\n" \
                                f"  > *\"{chunk['text'][:180]}...\"*\n\n"
            return fallback_ans, retrieved_chunks
            
        # 3. Construct Context-Rich Prompt
        prompt = cls.construct_prompt(query, retrieved_chunks)
        
        # 4. Generate AI response
        try:
            if provider == "gemini":
                genai.configure(api_key=api_key)
                # Use Gemini 1.5 Flash for high performance and speed
                model = genai.GenerativeModel('gemini-1.5-flash')
                response = model.generate_content(prompt)
                return response.text, retrieved_chunks
                
            elif provider == "openai":
                client = OpenAI(api_key=api_key)
                # Use GPT-4o-mini as a high quality default
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3
                )
                return response.choices[0].message.content, retrieved_chunks
                
            else:
                return f"Unsupported LLM provider: {provider}", []
                
        except Exception as e:
            return f"❌ **LLM API Error**: {str(e)}\n\nPlease ensure your API Key is valid and that you have remaining quota/clearance.", retrieved_chunks
