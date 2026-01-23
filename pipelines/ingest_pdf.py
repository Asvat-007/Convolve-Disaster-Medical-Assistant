import os
import uuid
from qdrant_client.http.models import PointStruct
import fitz

from app.embeddings import embed_text
from pipelines.chunking import chunk_text


def ingest_pdf(filepath: str, source: str):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    doc = fitz.open(filepath)

    points = []
    chunk_index = 0

    for page_no in range(len(doc)):
        page_text = doc[page_no].get_text("text") or ""
        page_text = page_text.replace("\xa0", " ").strip()

        if not page_text:
            continue

        chunks = chunk_text(page_text)

        for chunk in chunks:
            vec = embed_text(chunk)
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={
                        "source": source,      # ✅ stable
                        "page": page_no,
                        "chunk_index": chunk_index,
                        "text": chunk,
                        "domain": "medical",
                        "category": "pdf_document",
                    }
                )
            )
            chunk_index += 1

    doc.close()

    print(f"✅ PDF points created: {len(points)}")
    return points
