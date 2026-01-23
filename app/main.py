from fastapi import FastAPI, UploadFile, File, HTTPException
import os
import tempfile

from app.schemas import IngestRequest, AskRequest, AskResponse
from app.qdrant_db import ensure_collection, upsert_docs, search, get_qdrant_client, delete_by_source
from app.embeddings import embed_text
from app.groq_llm import generate_answer
from app.config import GROQ_API_KEY

from pipelines.ingest_json import ingest_json
from pipelines.ingest_pdf import ingest_pdf

app = FastAPI(title="Convolve Disaster + Medical KB API")


@app.on_event("startup")
def startup():
    ensure_collection()


@app.get("/")
def root():
    return {"status": "running", "collection": "disaster_kb"}


# ✅ Health endpoint
@app.get("/health")
async def health():
    status = {
        "api": "ok",
        "qdrant": "unknown",
        "embeddings": "unknown",
        "llm": {"groq_key_loaded": bool(GROQ_API_KEY)},
    }

    # Embeddings check
    try:
        _ = embed_text("health check")
        status["embeddings"] = "ok"
    except Exception as e:
        status["embeddings"] = f"error: {str(e)}"

    # Qdrant check
    try:
        client = get_qdrant_client()
        _ = client.get_collections()
        status["qdrant"] = "ok"
    except Exception as e:
        status["qdrant"] = f"error: {str(e)}"

    return status


# ✅ Ingest by file path (stable source = same path)
@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        ensure_collection()

        # ✅ remove old data
        delete_by_source(req.path)

        # ✅ ingest new points with stable source
        points = ingest_json(req.path, source=req.path)

        if not points:
            return {"inserted_points": 0}

        upsert_docs(points)
        return {"inserted_points": len(points)}

    except Exception as e:
        print("❌ INGEST ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))


# ✅ Ingest by uploading file directly (Swagger upload)
@app.post("/ingest-file")
async def ingest_file(file: UploadFile = File(...)):
    original_name = file.filename or ""
    filename = original_name.lower()

    if not (filename.endswith(".json") or filename.endswith(".pdf")):
        raise HTTPException(status_code=400, detail="Only .json and .pdf supported")

    # ✅ stable source (same filename always replaces old chunks)
    source = f"uploaded:{original_name}"

    tmp_path = None

    try:
        suffix = os.path.splitext(filename)[1]

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Ingest based on type
        if filename.endswith(".json"):
            points = ingest_json(tmp_path, source=source)
        else:
            points = ingest_pdf(tmp_path, source=source)

        if not points:
            return {"inserted_points": 0, "warning": "No valid points extracted from uploaded file"}

        # ✅ delete old points using stable source
        delete_by_source(source)

        # ✅ upsert fresh points
        upsert_docs(points)

        return {"inserted_points": len(points), "uploaded_file": original_name, "source": source}

    finally:
        # Delete temp file
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# -----------------------
# ✅ Output improvements
# -----------------------
def make_safety_steps(question: str) -> list[str]:
    q = question.lower()

    steps = ["Stay calm and move to a safe location."]

    # ✅ Disaster domain
    if any(k in q for k in ["earthquake", "tremor"]):
        steps += [
            "Drop, Cover, and Hold On.",
            "Stay away from windows, glass, and heavy objects.",
            "After shaking stops, check for injuries and gas/electric hazards.",
        ]
    elif any(k in q for k in ["flood", "water", "inundation"]):
        steps += [
            "Move to higher ground immediately.",
            "Avoid walking/driving through flood water.",
            "Turn off electricity if water enters your home.",
        ]
    elif any(k in q for k in ["fire", "smoke", "wildfire"]):
        steps += [
            "Move away from smoke/fire direction and evacuate safely.",
            "Cover nose and mouth with cloth to reduce smoke inhalation.",
            "Do not use elevators during evacuation.",
        ]
    elif any(k in q for k in ["heat", "heatwave", "dehydration"]):
        steps += [
            "Drink water or ORS frequently.",
            "Avoid direct sunlight during peak hours.",
            "Move the person to shade and cool them using wet cloth.",
        ]

    # ✅ Medical domain
    elif any(k in q for k in ["fever", "temperature", "viral", "cold", "flu"]):
        steps += [
            "Drink water/ORS and take proper rest.",
            "Monitor body temperature every few hours.",
            "Seek medical help if fever is very high or lasts more than 2–3 days.",
        ]
    elif any(k in q for k in ["bleeding", "cut", "wound", "injury"]):
        steps += [
            "Apply direct pressure with a clean cloth to stop bleeding.",
            "Elevate the injured part if possible.",
            "Seek urgent care if bleeding doesn’t stop within 10 minutes.",
        ]
    elif any(k in q for k in ["breath", "breathing", "asthma", "wheezing", "chest tight"]):
        steps += [
            "Sit upright and stay calm.",
            "Use prescribed inhaler if available.",
            "Call emergency services if breathing becomes severe or lips turn blue.",
        ]
    elif any(k in q for k in ["chest pain", "pain in my chest", "heart", "tightness"]):
        steps += [
            "Stop activity and sit down calmly.",
            "Call emergency immediately if pain is severe, lasts >10 minutes, or spreads to arm/jaw.",
            "Do NOT drive yourself if symptoms feel serious.",
            "Chew aspirin only if NOT allergic and advised by a doctor/emergency guidance.",
        ]
    else:
        steps += [
            "Follow official alerts and local authority guidance.",
            "Keep water, basic medicines, torch, and power bank ready.",
        ]

    return steps[:6]


def make_emergency_contacts_suggestion() -> list[str]:
    return [
        "Call your local emergency number immediately if someone is in danger.",
        "Contact nearby hospital/ambulance services.",
        "Contact local police/fire department if needed.",
        "Inform family/roommates and share your live location if possible.",
    ]


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):

    query_vector = embed_text(req.question)

    results = search(query_vector, limit=req.top_k, domain=req.domain)

    contexts = []
    sources = []

    for r in results:
        payload = r.payload or {}
        text = payload.get("text", "")

        contexts.append(text)

        sources.append(
            {
                "score": float(r.score),
                "source": payload.get("source", "unknown_source"),
                "chunk_index": payload.get("chunk_index", -1),
                "text_preview": (text[:120] + "...") if text else "",
            }
        )

    # ✅ Groq first
    answer = await generate_answer(req.question, contexts)
    llm_used = "groq"

    # ✅ Fallback
    if not answer:
        llm_used = "retrieval"
        answer = (
            "⚠️ LLM unavailable right now. Showing retrieval-based answer:\n\n"
            + "\n---\n".join(contexts[:3])
        )

    safety_steps = make_safety_steps(req.question)
    emergency_contacts_suggestion = make_emergency_contacts_suggestion()

    return AskResponse(
        answer=answer,
        sources=sources,
        safety_steps=safety_steps,
        emergency_contacts_suggestion=emergency_contacts_suggestion,
        llm_used=llm_used,
    )
