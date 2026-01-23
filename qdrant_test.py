import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
)

client.recreate_collection(
    collection_name="disaster_kb",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

print("✅ Connected to Qdrant Cloud & created collection: disaster_kb")
