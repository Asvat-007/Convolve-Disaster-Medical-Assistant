import streamlit as st
import requests

API = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Convolve Assistant",
    page_icon="🩺",
    layout="wide"
)

# -----------------------
# Header
# -----------------------
st.title("🩺 Convolve — Disaster + Medical Safety Assistant")
st.caption("AI + Qdrant + Groq powered safety guidance")

st.divider()

# -----------------------
# Sidebar
# -----------------------
with st.sidebar:
    st.header("Convolve")

    domain = st.selectbox("Domain", ["medical", "disaster"], index=0)
    top_k = st.slider("Top K", min_value=3, max_value=10, value=5)

    st.divider()

    st.subheader("📤 Upload File")
    up = st.file_uploader("Upload PDF or JSON", type=["pdf", "json"])

    if st.button("Ingest File", use_container_width=True):
        if not up:
            st.warning("Please upload a PDF or JSON first.")
        else:
            with st.spinner("Uploading + ingesting..."):
                files = {"file": (up.name, up.getvalue())}
                r = requests.post(f"{API}/ingest-file", files=files)

            if r.status_code == 200:
                st.success("Ingestion successful ✅")
                st.json(r.json())
            else:
                st.error("Ingestion failed ❌")
                st.write(r.text)

# -----------------------
# Main Area
# -----------------------
st.subheader("💬 Ask a Question")

q = st.text_input(
    "Your question",
    placeholder="Ask anything... ex: burns, bleeding, earthquake safety"
)

col1, col2 = st.columns([1, 1])

ask_btn = col1.button("Ask", use_container_width=True)
clear_btn = col2.button("Clear", use_container_width=True)

if "last_response" not in st.session_state:
    st.session_state.last_response = None

if clear_btn:
    st.session_state.last_response = None
    st.rerun()

if ask_btn and q.strip():
    payload = {"question": q.strip(), "top_k": top_k, "domain": domain}

    with st.spinner("Thinking..."):
        r = requests.post(f"{API}/ask", json=payload)

    if r.status_code == 200:
        st.session_state.last_response = r.json()
    else:
        st.error("Ask failed ❌")
        st.write(r.text)

# -----------------------
# Output
# -----------------------
data = st.session_state.last_response

if data:
    st.divider()

    c1, c2 = st.columns([2, 1])

    with c1:
        st.markdown("### ✅ Answer")
        st.write(data.get("answer", ""))

        st.markdown("### 📌 Sources")
        sources = data.get("sources", [])
        if not sources:
            st.info("No sources returned.")
        else:
            for i, s in enumerate(sources, 1):
                score = s.get("score", 0.0)
                src = s.get("source", "unknown")
                preview = s.get("text_preview", "")

                with st.expander(f"Source {i}  •  Score: {score:.3f}  •  {src}"):
                    st.write(preview)

    with c2:
        st.markdown("### 🛡️ Safety Steps")
        for step in data.get("safety_steps", []):
            st.markdown(f"- {step}")

        st.markdown("### 📞 Emergency Contacts")
        for c in data.get("emergency_contacts_suggestion", []):
            st.markdown(f"- {c}")

        st.markdown("### 🤖 LLM Used")
        st.code(data.get("llm_used", "unknown"))
