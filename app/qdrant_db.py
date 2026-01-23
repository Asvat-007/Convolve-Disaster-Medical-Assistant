from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from app.config import QDRANT_URL, QDRANT_API_KEY, COLLECTION_NAME
from qdrant_client.http.models import Filter, FieldCondition, MatchValue, FilterSelector

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

def ensure_collection(vector_size: int = 384):
    collections = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="source",
        field_schema="keyword"
    )

    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="domain",
        field_schema="keyword"
    )

    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="category",
        field_schema="keyword"
    )


def upsert_docs(points):
    client.upsert(collection_name=COLLECTION_NAME, points=points)

def search(query_vector, limit: int = 5, domain: str = None):
    qfilter = None

    if domain:
        qfilter = Filter(
            must=[
                FieldCondition(
                    key="domain",
                    match=MatchValue(value=domain)
                )
            ]
        )

    return client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=limit,
        query_filter=qfilter
    )

def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

def delete_by_source(source: str):
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=source)
                    )
                ]
            )
        )
    )
