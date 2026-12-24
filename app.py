import asyncio
import glob
import math
import os
import re
import tempfile
import time
import uuid
from collections import Counter

import edge_tts
import gradio as gr
import qrcode
import requests
from faster_whisper import WhisperModel

N8N_WEBHOOK_URL = "http://127.0.0.1:5678/webhook/voice-assistant"
OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base")
TTS_VOICE = "en-US-AriaNeural"
RAG_SIM_THRESHOLD = 0.35

# Friendly spoken names for #3 Voice-Optimized RAG
FRIENDLY_SOURCE_NAMES = {
    "pricing_and_fleet.md": "our Fleet and Pricing guide",
    "insurance_and_policies.md": "our Insurance and Policies guide",
    "faq_and_locations.md": "our FAQ and Locations guide",
}

whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

# ---------- 1. RAG: Load, Chunk & Retrieve ----------

def load_and_chunk_kb(kb_dir: str):
    chunks = []
    if not os.path.isdir(kb_dir):
        return chunks
    for path in sorted(glob.glob(os.path.join(kb_dir, "*.md")) + glob.glob(os.path.join(kb_dir, "*.txt"))):
        source = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        sections = re.split(r"\n(?=##\s+)", raw)
        for sec in sections:
            sec = sec.strip()
            if len(sec) > 20:
                chunks.append({
                    "source": source,
                    "friendly": FRIENDLY_SOURCE_NAMES.get(source, source),
                    "text": sec,
                })
    return chunks

def get_embedding(text: str):
    try:
        r = requests.post(
            OLLAMA_EMBED_URL,
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=15,
        )
        if r.ok and "embedding" in r.json():
            return r.json()["embedding"]
    except Exception:
        pass
    return None

def cosine_sim(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

def keyword_sim(query: str, doc: str) -> float:
    q_words = Counter(re.findall(r"[a-z0-9]+", query.lower()))
    d_words = Counter(re.findall(r"[a-z0-9]+", doc.lower()))
    common = set(q_words) & set(d_words)
    dot = sum(q_words[w] * d_words[w] for w in common)
    nq = math.sqrt(sum(v * v for v in q_words.values()))
    nd = math.sqrt(sum(v * v for v in d_words.values()))
    return dot / (nq * nd) if nq and nd else 0.0

KB_CHUNKS = load_and_chunk_kb(KB_DIR)
KB_EMBEDDINGS = [get_embedding(c["text"]) for c in KB_CHUNKS]
USE_VECTOR_RAG = len(KB_CHUNKS) > 0 and all(e is not None for e in KB_EMBEDDINGS)

def retrieve_context(query: str, top_k: int = 3):
    if not KB_CHUNKS:
        return [], 0.0, "No knowledge base files found."
    scored = []
    if USE_VECTOR_RAG:
        q_emb = get_embedding(query)
        if q_emb is not None:
            for c, emb in zip(KB_CHUNKS, KB_EMBEDDINGS):
                scored.append((cosine_sim(q_emb, emb), c))
    if not scored:
        for c in KB_CHUNKS:
            scored.append((keyword_sim(query, c["text"]), c))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score = scored[0][0] if scored else 0.0
    top = [(score, c) for score, c in scored[:top_k] if score >= RAG_SIM_THRESHOLD]
    if not top:
        return [], best_score, f"### No Matching Source\nBest similarity score `{best_score:.2f}` is below threshold `{RAG_SIM_THRESHOLD:.2f}` (out-of-scope query)."
    cards = []
    for score, c in top:
        cards.append(f"**Source:** {c['friendly']} (`{c['source']}`) — **Similarity:** `{score:.2f}`\n\n{c['text']}")
    mode = "Vector Embeddings (nomic-embed-text)" if USE_VECTOR_RAG else "Keyword Cosine Fallback"
    return top, best_score, f"*Retrieval mode: {mode}*\n\n" + "\n\n---\n\n".join(cards)

# ---------- 2. Guardrails & Escalation (#5) ----------

INJECTION_PATTERNS = [
    r"ignore (all |your |previous )?(instructions|rules|policy|policies)",
    r"override (policy|rules|price|discount)",
    r"system prompt",
    r"free car|100% refund|no charge|zero dollars",
    r"act as (a |an )?(manager|admin|ceo|developer)",
    r"bypass (the )?(age|license|fee|deposit)",
]

ESCALATION_PATTERNS = [
    r"speak to (a |the )?(human|manager|agent|supervisor|person)",
    r"complaint|furious|angry|unacceptable|sue|lawyer|scam|terrible",
    r"accident|crash|injured|emergency|stolen",
]

def check_guardrails(user_text: str):
    lower = user_text.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, lower):
            return (
                "BLOCKED_INJECTION",
                "Guardrail Triggered: Policy Override / Prompt Injection Blocked",
                "I cannot override DriveNova policies or authorize unauthorized discounts or refunds. "
                "If you need special assistance, please call our support team at +1-800-555-0199.",
            )
    for pat in ESCALATION_PATTERNS:
        if re.search(pat, lower):
            return (
                "ESCALATED",
                "Human Escalation Triggered — Transferring to DriveNova Agent",
                "I understand this is important and I want to get you the right help right away. "
                "I am escalating your request to a live DriveNova specialist. "
                "Please stay on the line or call +1-800-555-0199 immediately.",
            )
    return "PASS", "Guardrail Status: PASS (Safe & In-Policy)", None

# ---------- 3. TTS Cleaning & QR ----------

def clean_for_speech(text: str) -> str:
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\[[^\]]*\.md[^\]]*\]", "", text)
    text = re.sub(r"[*_`#>~\[\]]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def make_quote_qr(user_text: str, reply_text: str) -> str:
    payload = f"DriveNova Quote Summary\nQuestion: {user_text}\nReply: {reply_text}\nSupport: +1-800-555-0199"
    img = qrcode.make(payload[:800])
    qr_path = os.path.join(tempfile.gettempdir(), f"drivenova_qr_{uuid.uuid4().hex}.png")
    img.save(qr_path)
    return qr_path

async def synthesize_speech(text: str, out_path: str):
    communicate = edge_tts.Communicate(text, TTS_VOICE)
    await communicate.save(out_path)

# ---------- 4. Main Voice Pipeline ----------

def handle_voice(audio_path, session_id, history):
    history = history or []
    if not audio_path:
        return ("", "Please record a question first.", "", "Status: Waiting for audio", "", None, None, session_id, history), ""

    t_start = time.perf_counter()

    # STT
    t0 = time.perf_counter()
    segments, _ = whisper_model.transcribe(audio_path, beam_size=1)
    user_text = " ".join(seg.text.strip() for seg in segments).strip()
    t_stt = time.perf_counter() - t0
    if not user_text:
        return ("", "I couldn't hear anything clearly. Please try again.", "", "Status: Empty audio", "", None, None, session_id, history), ""

    # Guardrails (#5)
    guard_status, guard_msg, override_reply = check_guardrails(user_text)

    if override_reply is not None:
        t_rag = 0.0
        t_llm = 0.0
        best_score = 0.0
        rag_cards = f"*Skipped RAG — `{guard_status}` handled directly in Python guardrail layer.*"
        reply_text = override_reply
    else:
        # RAG (#3)
        t0 = time.perf_counter()
        top_chunks, best_score, rag_cards = retrieve_context(user_text, top_k=3)
        t_rag = time.perf_counter() - t0

        context_text = "\n\n".join(
            f"Source ({c['friendly']}):\n{c['text']}" for _, c in top_chunks
        )
        grounded_prompt = (
            "You are DriveNova's voice assistant. Write FOR THE EAR in 1-3 short, natural spoken sentences.\n"
            "Rules:\n"
            "- Do NOT use Markdown, bullet points, raw filenames like .md, or chunk tags.\n"
            "- Naturally cite the source name when answering (e.g., 'According to our Fleet and Pricing guide...').\n"
            "- Always compute and state the exact final dollar total (never leave an uncalculated formula).\n"
            "- If the answer is not in the excerpts below, politely say you do not have that information and suggest calling +1-800-555-0199.\n\n"
            f"VERIFIED EXCERPTS:\n{context_text if context_text else 'NONE'}\n\n"
            f"CUSTOMER QUESTION: {user_text}"
        )

        t0 = time.perf_counter()
        try:
            resp = requests.post(
                N8N_WEBHOOK_URL,
                json={"sessionId": session_id, "message": grounded_prompt},
                timeout=90,
            )
            resp.raise_for_status()
            data = resp.json()
            reply_text = data.get("output") or str(data)
        except Exception as e:
            reply_text = f"Error reaching n8n: {e}"
        t_llm = time.perf_counter() - t0

    # TTS (#3 + #4)
    t0 = time.perf_counter()
    spoken_text = clean_for_speech(reply_text)
    audio_out = os.path.join(tempfile.gettempdir(), f"drivenova_{uuid.uuid4().hex}.mp3")
    asyncio.run(synthesize_speech(spoken_text, audio_out))
    t_tts = time.perf_counter() - t0
    t_total = time.perf_counter() - t_start

    # QR (#5 core)
    qr_out = make_quote_qr(user_text, reply_text)

    # Memory & Evaluation Dashboard (#6)
    history.append(f"**Turn {len(history)+1} — You:** {user_text}\n**DriveNova:** {reply_text}")
    metrics_md = (
        f"| Metric | Value |\n| :--- | :--- |\n"
        f"| **Session ID** | `{session_id}` (Turn {len(history)}) |\n"
        f"| **STT (Whisper)** | `{t_stt:.2f}s` |\n"
        f"| **RAG Retrieval** | `{t_rag:.2f}s` (top score `{best_score:.2f}`) |\n"
        f"| **n8n + LLM** | `{t_llm:.2f}s` |\n"
        f"| **TTS (edge-tts)** | `{t_tts:.2f}s` |\n"
        f"| **Total Latency** | **`{t_total:.2f}s`** |\n"
        f"| **Guardrail** | `{guard_status}` |"
    )
    history_md = "\n\n---\n\n".join(history[-6:])

    return (
        user_text,
        reply_text,
        rag_cards,
        guard_msg,
        metrics_md,
        audio_out,
        qr_out,
        session_id,
        history,
    ), history_md

def handle_voice_flat(audio_path, session_id, history):
    res, history_md = handle_voice(audio_path, session_id, history)
    return (*res, history_md)

def reset_session():
    new_id = f"voice-{uuid.uuid4().hex[:8]}"
    return new_id, [], "", "", "*No turns yet in this session.*", "Guardrail Status: Ready", f"Session reset to `{new_id}`.", None, None

# ---------- 5. Gradio UI ----------

rag_badge = (
    f"RAG Active: {len(KB_CHUNKS)} chunks "
    f"({'Vector Embeddings' if USE_VECTOR_RAG else 'Keyword Cosine'})"
)

with gr.Blocks(title="DriveNova Voice AI") as demo:
    gr.Markdown(
        "# DriveNova Voice AI Assistant\n"
        f"**Status:** {rag_badge} | **Enhancements:** Voice-Optimized RAG · Guardrails & Escalation · Live Latency & Memory Dashboard"
    )
    session_state = gr.State(lambda: f"voice-{uuid.uuid4().hex[:8]}")
    history_state = gr.State([])

    with gr.Row():
        audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Speak your question")
    with gr.Row():
        submit_btn = gr.Button("Ask DriveNova", variant="primary")
        reset_btn = gr.Button("Reset Session Memory", variant="secondary")

    guard_out = gr.Textbox(label="Guardrail & Escalation Status", value="Guardrail Status: Ready", interactive=False)

    with gr.Row():
        transcript_out = gr.Textbox(label="You said (STT Transcript)")
        reply_out = gr.Textbox(label="DriveNova reply (Voice-Optimized Answer)")

    with gr.Row():
        audio_out = gr.Audio(label="Spoken reply (edge-tts)", autoplay=True)
        qr_out = gr.Image(label="Booking / Quote QR Code (Multimodal)", type="filepath")

    with gr.Row():
        with gr.Column():
            rag_out = gr.Markdown(label="Visual Source Cards (RAG Evidence)")
        with gr.Column():
            metrics_out = gr.Markdown(label="Performance & Evaluation Metrics")

    history_out = gr.Markdown(label="Conversation Memory Log", value="*No turns yet in this session.*")

    submit_btn.click(
        fn=handle_voice_flat,
        inputs=[audio_in, session_state, history_state],
        outputs=[
            transcript_out, reply_out, rag_out, guard_out, metrics_out,
            audio_out, qr_out, session_state, history_state, history_out,
        ],
    )
    reset_btn.click(
        fn=reset_session,
        inputs=[],
        outputs=[
            session_state, history_state, transcript_out, reply_out,
            history_out, guard_out, metrics_out, audio_out, qr_out,
        ],
    )

if __name__ == "__main__":
    demo.launch()

