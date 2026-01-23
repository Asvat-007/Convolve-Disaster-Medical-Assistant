import os
from uuid import uuid4
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from sentence_transformers import SentenceTransformer

load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
)

COLLECTION = "disaster_kb"
EMBED_SIZE = 384

# Create fresh collection (clean start)
client.recreate_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(size=EMBED_SIZE, distance=Distance.COSINE),
)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

docs = [
    {"text": "Flood safety: Move to higher ground. Avoid walking/driving through floodwater. Turn off electricity if safe.", "type": "flood"},
    {"text": "Earthquake safety: Drop, Cover, and Hold On. Stay away from windows. Evacuate calmly after shaking stops.", "type": "earthquake"},
    {"text": "Cyclone safety: Stay indoors, secure loose objects, charge devices, store clean drinking water.", "type": "cyclone"},
    {"text": "Fire safety: If clothes catch fire, Stop, Drop, and Roll. Use stairs not elevators. Call emergency services.", "type": "fire"},
    {"text": "India emergency helpline: Dial 112 for emergency assistance.", "type": "helpline"},
]

# Embed + Upload
vectors = model.encode([d["text"] for d in docs]).tolist()

points = []
for d, v in zip(docs, vectors):
    points.append(
        PointStruct(
            id=str(uuid4()),
            vector=v,
            payload=d
        )
    )

client.upsert(collection_name=COLLECTION, points=points)
print(f"✅ Inserted {len(points)} documents into {COLLECTION}")

# Search test
query = "What should I do if flood water is entering my home?"
qvec = model.encode(query).tolist()

results = client.query_points(
    collection_name=COLLECTION,
    query=qvec,
    limit=3,
    with_payload=True
).points


print("\n🔎 Query:", query)
print("\nTop results:")
for i, r in enumerate(results, 1):
    print(f"{i}) score={r.score:.4f} | type={r.payload.get('type')}")
    print("   ", r.payload.get("text"))
