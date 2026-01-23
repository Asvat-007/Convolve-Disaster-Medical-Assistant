import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM  # ✅ important

from google import genai  # new sdk

load_dotenv()

# ---------------- CONFIG ----------------
COLLECTION = "disaster_kb"

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# ---------------- INIT ----------------
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ CrewAI Gemini LLM
crew_llm = LLM(model="gemini/gemini-flash-latest", api_key=GOOGLE_API_KEY)


# ✅ Direct Gemini (for final formatting)
genai_client = genai.Client(api_key=GOOGLE_API_KEY)


# ---------------- QDRANT TOOL ----------------
def qdrant_retrieve(query: str, top_k: int = 3) -> str:
    qvec = embed_model.encode(query).tolist()

    results = client.query_points(
        collection_name=COLLECTION,
        query=qvec,
        limit=top_k,
        with_payload=True
    ).points

    lines = []
    for i, r in enumerate(results, 1):
        lines.append(
            f"{i}) score={r.score:.4f} | type={r.payload.get('type')}\n"
            f"   {r.payload.get('text')}"
        )
    return "\n".join(lines)


def gemini_answer(prompt: str) -> str:
    resp = genai_client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )
    return resp.text


# ---------------- AGENTS ----------------
retriever = Agent(
    role="Disaster Information Retriever",
    goal="Select the best safety evidence for the user's emergency query.",
    backstory="You are an expert in searching emergency guidelines and selecting the most relevant evidence.",
    llm=crew_llm,
    verbose=True
)

advisor = Agent(
    role="Safety Advisor",
    goal="Give safe emergency guidance based ONLY on retrieved evidence. No hallucination.",
    backstory="You respond in a calm and clear manner like an emergency response assistant.",
    llm=crew_llm,
    verbose=True
)

recommender = Agent(
    role="Action Recommender",
    goal="Provide a short checklist of next actions based on the evidence.",
    backstory="You give practical next steps that help the user immediately.",
    llm=crew_llm,
    verbose=True
)


# ---------------- MAIN ----------------
def run_mas(query: str):
    evidence = qdrant_retrieve(query)

    t1 = Task(
        description=f"""
User query:
{query}

Retrieved evidence from Qdrant:
{evidence}

Summarize the best evidence in 3 short lines.
""",
        expected_output="3-line evidence summary",
        agent=retriever
    )

    t2 = Task(
        description=f"""
User query:
{query}

Evidence:
{evidence}

Write a safe helpful answer using ONLY the evidence above.
""",
        expected_output="Grounded safety answer",
        agent=advisor
    )

    t3 = Task(
        description=f"""
User query:
{query}

Evidence:
{evidence}

Give a checklist of 5 next actions.
""",
        expected_output="5 bullet checklist",
        agent=recommender
    )

    crew = Crew(
        agents=[retriever, advisor, recommender],
        tasks=[t1, t2, t3],
        process=Process.sequential,
        verbose=True
    )

    _ = crew.kickoff()

    # Final formatted response + show evidence clearly
    final_prompt = f"""
You are a Disaster Safety Assistant.

USER QUERY:
{query}

EVIDENCE FROM DATABASE (QDRANT):
{evidence}

Return final answer in this exact format:

1) Short Answer (2-4 lines)
2) Recommended Next Steps (5 bullets)
3) Evidence Used (mention evidence numbers like 1,2,3)
"""
    final_answer = gemini_answer(final_prompt)

    print("\n==============================")
    print("✅ FINAL OUTPUT")
    print("==============================\n")
    print(final_answer)


if __name__ == "__main__":
    q = input("Ask your emergency query: ")
    run_mas(q)
