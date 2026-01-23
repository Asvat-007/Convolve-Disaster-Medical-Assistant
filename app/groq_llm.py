import httpx
from typing import Optional, Dict, Any
from app.config import GROQ_API_KEY, GROQ_MODEL


async def generate_answer(question: str, contexts: list[str]) -> Optional[str]:
    if not GROQ_API_KEY:
        return None

    context_block = "\n\n---\n\n".join(contexts[:5])

    prompt = f"""
You are a Disaster + Health Safety Assistant.

RULES:
- Answer ONLY using the context below.
- If context is insufficient say: "I don't have enough information in the knowledge base."
- Give short, actionable steps.
- For life-threatening situations, advise contacting local emergency services.

CONTEXT:
{context_block}

QUESTION:
{question}

Write the answer in clear bullet points.
""".strip()

    url = "https://api.groq.com/openai/v1/chat/completions"

    payload: Dict[str, Any] = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful emergency safety assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 450,
    }

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(url, json=payload, headers=headers)
            r.raise_for_status()
            data = r.json()

        return data["choices"][0]["message"]["content"].strip()

    except Exception as e:
        print("❌ Groq API Error:", str(e))
        return None
