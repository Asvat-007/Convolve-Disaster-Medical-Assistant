def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30):
    text = text.replace("\n", " ").strip()
    words = text.split()

    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        i += (chunk_size - overlap)

    return chunks
