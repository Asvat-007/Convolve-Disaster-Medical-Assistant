import json
import uuid
from qdrant_client.http.models import PointStruct

from app.embeddings import embed_text
from pipelines.chunking import chunk_text


def ingest_json(filepath: str, source: str):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    points = []

    for item in data:
        title = item.get("title", "Untitled")

        content = (
            item.get("text")
            or item.get("content")
            or item.get("description")
            or ""
        )

        if not content.strip():
            continue

        for idx, chunk in enumerate(chunk_text(content)):
            vec = embed_text(chunk)

            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={
                        "source": source,      # ✅ stable
                        "title": title,
                        "chunk_index": idx,
                        "text": chunk,
                        "domain": item.get("domain", "medical"),
                        "category": item.get("category", "general"),
                    }
                )
            )

    print(f"✅ Ingested points from JSON: {len(points)}")
    return points
