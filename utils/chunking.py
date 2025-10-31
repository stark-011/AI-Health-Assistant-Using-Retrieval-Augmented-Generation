import re

def clean_text(s):
    s = s.replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s

def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(clean_text(chunk))
        i += chunk_size - overlap
    return chunks
