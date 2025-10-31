import os
import pickle
import numpy as np
import faiss
import requests
import json
import html
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBED_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

# Load the FAISS index and text chunks only once when the module is imported
try:
    index = faiss.read_index("rag/faiss.index")
    with open("rag/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)["chunks"]
except FileNotFoundError:
    print("ERROR: Index files not found. Please run build_index.py first.")
    index = None
    chunks = []

def embed_query(q):
    """Encodes the user's query into a vector."""
    vector = EMBED_MODEL.encode([q])[0].astype(np.float32)
    vector /= np.linalg.norm(vector)
    return vector

def retrieve(query, top_k=3):
    """Retrieves the most relevant text chunks from the knowledge base."""
    if index is None:
        return []
    qv = embed_query(query).reshape(1, -1)
    _, I = index.search(qv, top_k)
    return [chunks[i] for i in I[0]]

def answer_query(query, top_k=3):
    """
    Generator function that retrieves context and streams the bot's answer.
    It yields each piece of the response as it's generated.
    """
    context = "\n\n---\n\n".join(retrieve(query, top_k))
    
    system_prompt = (
        "You are a helpful public-health assistant. "
        "Answer the user's question based ONLY on the provided context. "
        "If the context is not enough to answer, say 'I don’t know based on the information provided.' and then offer general advice. "
        "Format your answer using sentence and give one line after every sentence for readability. "
        "Do not use markdown syntax."
    )
    
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

    try:
        # This request now streams the response
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "gemma:2b", # Ensure you have this model
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "stream": True, # This is the key change to enable streaming
                "options": {"temperature": 0.2}
            },
            stream=True, # The requests library also needs to know it's a stream
            timeout=60
        )
        response.raise_for_status()
        
        # Iterate over the response line by line as it comes in
        for line in response.iter_lines():
            if line:
                # Each line is a JSON object; we parse it to get the content
                chunk = json.loads(line)
                content = chunk["message"]["content"]
                content = html.unescape(content) 
                yield content # Yield each piece of text

        # Finally, yield the disclaimer at the end of the stream
        disclaimer = "<br><br><i>This is not medical advice. Consult a doctor for personal concerns.</i>"
        yield disclaimer

    except requests.exceptions.RequestException as e:
        print(f"Error calling Ollama: {e}")
        yield "Sorry, I couldn't connect to the local AI model. Please ensure Ollama is running."
