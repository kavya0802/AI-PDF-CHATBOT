import os
import json
import math
import re
import numpy as np
import google.generativeai as genai
from openai import OpenAI

# Directory to save the vector index files
INDEX_DIR = os.path.dirname(os.path.abspath(__file__))

class LocalEmbedderFallback:
    """
    A lightweight, pure-python term frequency vectorizer.
    Serves as an instant, zero-dependency local fallback when no API key is configured.
    """
    def __init__(self):
        self.vocab = {}
        self.idf = {}
        self.stop_words = {
            'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'arent',
            'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can',
            'cant', 'cannot', 'co', 'con', 'could', 'couldnt', 'did', 'didnt', 'do', 'does', 'doesnt', 'doing', 'dont',
            'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'hadnt', 'has', 'hasnt', 'have', 'havent',
            'having', 'he', 'hed', 'hell', 'hes', 'her', 'here', 'heres', 'hers', 'herself', 'him', 'himself', 'his',
            'how', 'hows', 'i', 'id', 'ill', 'im', 'ive', 'if', 'in', 'into', 'is', 'isnt', 'it', 'its', 'itself',
            'lets', 'me', 'more', 'most', 'mustnt', 'my', 'myself', 'no', 'nor', 'not', 'of', 'off', 'on', 'once',
            'only', 'or', 'other', 'ought', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 'same', 'shant', 'she',
            'shed', 'shell', 'shes', 'should', 'shouldnt', 'so', 'some', 'such', 'than', 'that', 'thats', 'the',
            'their', 'theirs', 'them', 'themselves', 'then', 'there', 'theres', 'these', 'they', 'theyd', 'theyll',
            'theyre', 'theyve', 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was',
            'wasnt', 'we', 'wed', 'well', 'were', 'weve', 'werent', 'what', 'whats', 'when', 'whens', 'where',
            'wheres', 'which', 'while', 'who', 'whos', 'whom', 'why', 'whys', 'with', 'wont', 'would', 'wouldnt',
            'you', 'youd', 'youll', 'youre', 'youve', 'your', 'yours', 'yourself', 'yourselves'
        }

    def _tokenize(self, text: str) -> list[str]:
        """Cleans and tokenizes raw text."""
        text = text.lower()
        words = re.findall(r'\b[a-z0-9]{2,}\b', text)
        return [w for w in words if w not in self.stop_words]

    def fit_transform(self, documents: list[str]) -> list[list[float]]:
        """Fits vocabulary and IDF on documents, returning normalized TF-IDF representations."""
        # 1. Build Vocab & count doc frequencies
        doc_counts = {}
        tokenized_docs = []
        
        for doc in documents:
            tokens = self._tokenize(doc)
            tokenized_docs.append(tokens)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_counts[token] = doc_counts.get(token, 0) + 1
                
        # 2. Build Vocabulary mapping
        self.vocab = {token: idx for idx, token in enumerate(sorted(doc_counts.keys()))}
        num_docs = len(documents)
        
        # 3. Compute Inverse Document Frequencies (IDF) with smoothing
        self.idf = {}
        for token, count in doc_counts.items():
            self.idf[token] = math.log((1 + num_docs) / (1 + count)) + 1
            
        # 4. Generate TF-IDF Vectors
        vectors = []
        for tokens in tokenized_docs:
            vector = [0.0] * len(self.vocab)
            # Count word frequencies in current doc
            tf = {}
            for token in tokens:
                if token in self.vocab:
                    tf[token] = tf.get(token, 0) + 1
            
            # Compute TF-IDF weights
            for token, count in tf.items():
                idx = self.vocab[token]
                # Normalize term frequency
                tf_val = count / len(tokens) if tokens else 0
                vector[idx] = tf_val * self.idf[token]
                
            # L2 Normalize the vector
            norm = math.sqrt(sum(x*x for x in vector))
            if norm > 0:
                vector = [x / norm for x in vector]
            vectors.append(vector)
            
        return vectors

    def transform(self, query: str) -> list[float]:
        """Vectorizes a single query text using fitted vocabulary and IDF."""
        tokens = self._tokenize(query)
        vector = [0.0] * len(self.vocab)
        
        tf = {}
        for token in tokens:
            if token in self.vocab:
                tf[token] = tf.get(token, 0) + 1
                
        for token, count in tf.items():
            idx = self.vocab[token]
            tf_val = count / len(tokens) if tokens else 0
            vector[idx] = tf_val * self.idf[token]
            
        # L2 Normalize
        norm = math.sqrt(sum(x*x for x in vector))
        if norm > 0:
            vector = [x / norm for x in vector]
            
        return vector

class VectorStore:
    """
    A lightweight, robust, persistent Vector Database.
    Handles semantic embedding operations, fallback TF-IDF transformations,
    and cosine similarity matching.
    """
    def __init__(self, pdf_id: int):
        self.pdf_id = pdf_id
        self.index_path = os.path.join(INDEX_DIR, f"index_{pdf_id}.json")
        self.chunks = []            # Holds raw text chunks: [{"text": "...", "page": 1}]
        self.embeddings = []        # Holds list of lists (numerical float vectors)
        self.local_model = None     # Holds LocalEmbedderFallback if active
        
    def _get_api_embedding(self, text: str, api_key: str, provider: str) -> list[float]:
        """Calls external APIs (Gemini or OpenAI) to generate vector embeddings."""
        if provider == "gemini":
            genai.configure(api_key=api_key)
            # Use models/embedding-001 or models/text-embedding-004
            response = genai.embed_content(
                model="models/embedding-001",
                content=text,
                task_type="retrieval_document"
            )
            return response["embedding"]
        elif provider == "openai":
            client = OpenAI(api_key=api_key)
            response = client.embeddings.create(
                input=text,
                model="text-embedding-3-small"
            )
            return response.data[0].embedding
        else:
            raise ValueError(f"Unknown embedding provider: {provider}")

    def add_chunks(self, raw_chunks: list[dict], api_key: str = None, provider: str = "gemini") -> bool:
        """
        Vectorizes input chunks and appends them to the store.
        If an API key is provided, triggers remote API embeddings. 
        Otherwise, triggers local TF-IDF vectorization.
        """
        self.chunks = raw_chunks
        
        if api_key and api_key.strip():
            print(f"[VECTOR STORE] Generating API embeddings using {provider}...")
            self.embeddings = []
            for i, chunk in enumerate(self.chunks):
                try:
                    emb = self._get_api_embedding(chunk["text"], api_key, provider)
                    self.embeddings.append(emb)
                except Exception as e:
                    print(f"[VECTOR STORE ERROR] Failed at chunk {i}: {e}. Falling back to local embedder.")
                    api_key = None  # Force local fallback for remaining elements if API fails
                    break
                    
        # Local Fallback
        if not api_key or not api_key.strip():
            print("[VECTOR STORE] Generating local bag-of-words TF-IDF embeddings (Fallback)...")
            self.local_model = LocalEmbedderFallback()
            texts = [c["text"] for c in self.chunks]
            self.embeddings = self.local_model.fit_transform(texts)
            
        self.save()
        return True

    def search(self, query: str, top_k: int = 4, api_key: str = None, provider: str = "gemini") -> list[dict]:
        """
        Executes a Cosine-Similarity query on the dataset.
        Returns the top_k most semantically related chunks.
        """
        if not self.embeddings or not self.chunks:
            return []
            
        # Get query embedding vector
        query_vector = None
        is_api = api_key and api_key.strip()
        
        if is_api:
            try:
                query_vector = self._get_api_embedding(query, api_key, provider)
            except Exception as e:
                print(f"[VECTOR STORE ERROR] API embedding failed: {e}. Falling back to local similarity search.")
                is_api = False
                
        if not is_api:
            if self.local_model is None:
                # Re-fit local model on stored chunks if not active
                self.local_model = LocalEmbedderFallback()
                texts = [c["text"] for c in self.chunks]
                self.embeddings = self.local_model.fit_transform(texts)
            query_vector = self.local_model.transform(query)
            
        # Compute Cosine Similarities
        scores = []
        q_vec = np.array(query_vector)
        q_norm = np.linalg.norm(q_vec)
        
        if q_norm == 0:
            return self.chunks[:top_k]  # Return first items if query is blank or words are out-of-vocab
            
        for idx, emb_vector in enumerate(self.embeddings):
            e_vec = np.array(emb_vector)
            e_norm = np.linalg.norm(e_vec)
            
            if e_norm == 0:
                score = 0.0
            else:
                score = np.dot(q_vec, e_vec) / (q_norm * e_norm)
                
            scores.append((score, self.chunks[idx]))
            
        # Sort by score descending
        scores.sort(key=lambda x: x[0], reverse=True)
        
        # Return top K matching chunks with similarity score added
        results = []
        for score, chunk in scores[:top_k]:
            c_copy = chunk.copy()
            c_copy["score"] = float(score)
            results.append(c_copy)
            
        return results

    def save(self) -> bool:
        """Serializes and saves the index database to disk as a JSON cache file."""
        try:
            os.makedirs(INDEX_DIR, exist_ok=True)
            
            # Serialize local model vocab and idf if it exists
            local_model_data = None
            if self.local_model:
                local_model_data = {
                    "vocab": self.local_model.vocab,
                    "idf": self.local_model.idf
                }
                
            data = {
                "pdf_id": self.pdf_id,
                "chunks": self.chunks,
                "embeddings": self.embeddings,
                "local_model": local_model_data
            }
            
            with open(self.index_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"[VECTOR STORE] Successfully saved vector index to {self.index_path}")
            return True
        except Exception as e:
            print(f"[VECTOR STORE ERROR] Failed to save index: {e}")
            return False

    def load(self) -> bool:
        """Loads and deserializes the index database cache from disk if it exists."""
        if not os.path.exists(self.index_path):
            return False
            
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            self.pdf_id = data["pdf_id"]
            self.chunks = data["chunks"]
            self.embeddings = data["embeddings"]
            
            local_model_data = data.get("local_model")
            if local_model_data:
                self.local_model = LocalEmbedderFallback()
                self.local_model.vocab = local_model_data["vocab"]
                self.local_model.idf = local_model_data["idf"]
            else:
                self.local_model = None
                
            print(f"[VECTOR STORE] Successfully loaded vector index from {self.index_path}")
            return True
        except Exception as e:
            print(f"[VECTOR STORE ERROR] Failed to load index: {e}")
            return False
