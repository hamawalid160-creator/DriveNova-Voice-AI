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

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root, body, .gradio-container {
    background: #09090b !important;
    color: #f4f4f5 !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 24px 20px !important;
}

/* Headings */
.gradio-container h1 {
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em !important;
    background: linear-gradient(90deg, #ffffff 0%, #a5b4fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px !important;
}

/* Cards & Input Panels */
.gradio-container .block,
.gradio-container .form,
.gradio-container .gr-box,
.gradio-container .panel {
    background: #111114 !important;
    border: 1px solid #27272a !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.35) !important;
}

/* Labels */
.gradio-container label > span,
.gradio-container .label-wrap > span {
    color: #a1a1aa !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
}

/* Text inputs & textareas */
.gradio-container textarea,
.gradio-container input[type="text"] {
    background: #09090b !important;
    border: 1px solid #27272a !important;
    border-radius: 10px !important;
    color: #f4f4f5 !important;
    font-size: 0.95rem !important;
    padding: 12px !important;
}

.gradio-container textarea:focus,
.gradio-container input[type="text"]:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
    outline: none !important;
}

/* Primary Button */
.gradio-container button.primary {
    background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 12px 20px !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 16px rgba(79, 70, 229, 0.35) !important;
}

.gradio-container button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 24px rgba(79, 70, 229, 0.55) !important;
}

/* Secondary Button */
.gradio-container button.secondary {
    background: #18181b !important;
    border: 1px solid #3f3f46 !important;
    border-radius: 12px !important;
    color: #e4e4e7 !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}

.gradio-container button.secondary:hover {
    background: #27272a !important;
    border-color: #52525b !important;
}

/* Markdown cards */
.gradio-container .prose {
    color: #e4e4e7 !important;
    font-size: 0.93rem !important;
    line-height: 1.6 !important;
}

/* Hide noisy Gradio footer */
footer {
    display: none !important;
}
"""


# --- Embedded Hands-Free Wake Word ("Wake up Nova") ---
import threading, time, wave, tempfile, winsound
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

WAKE_THREAD_STATE = {
    "enabled": False,
    "thread": None,
    "version": 0,
    "last_seen": 0,
    "status": "Hands-Free: Off",
    "latest": None,
}
_WAKE_LOCK = threading.Lock()
_WAKE_MODEL = None
_TARGET_RATE = 16000
_WAKE_PHRASES = ["wake up nova", "wakeup nova", "wake up, nova", "hey nova", "wake up noah", "wake up mobile", "wake up, mobile"]

def _pick_wake_mic():
    for dev in [1, 5, 4, 9, None]:
        try:
            info = sd.query_devices(dev, "input")
            sr = int(info["default_samplerate"])
            for ch in [1, min(2, max(1, int(info["max_input_channels"])))]:
                with sd.InputStream(device=dev, samplerate=sr, channels=ch, dtype="float32"):
                    pass
                return dev, sr, ch
        except Exception:
            continue
    return None, 48000, 1

def _to_mono_16k(audio, src_rate):
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    if src_rate == _TARGET_RATE:
        return audio
    n = int(len(audio) * _TARGET_RATE / src_rate)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)

def _save_wav(audio_f32, path):
    pcm16 = np.int16(np.clip(audio_f32, -1.0, 1.0) * 32767)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_TARGET_RATE)
        wf.writeframes(pcm16.tobytes())

def _wake_loop():
    global _WAKE_MODEL
    dev, sr, ch = _pick_wake_mic()
    if _WAKE_MODEL is None:
        _WAKE_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")

    while WAKE_THREAD_STATE["enabled"]:
        try:
            WAKE_THREAD_STATE["status"] = "Hands-Free: Listening for 'Wake up Nova'..."
            audio = sd.rec(int(2.5 * sr), samplerate=sr, channels=ch, dtype="float32", device=dev)
            sd.wait()
            if not WAKE_THREAD_STATE["enabled"]:
                break
            chunk = _to_mono_16k(audio, sr)
            if float(np.sqrt(np.mean(chunk ** 2))) < 0.008:
                continue

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wpath = tmp.name
            _save_wav(chunk, wpath)
            segs, _ = _WAKE_MODEL.transcribe(wpath, language="en", vad_filter=True, initial_prompt='Wake up Nova')
            text = " ".join(s.text for s in segs).strip().lower()

            if any(p in text for p in _WAKE_PHRASES):
                WAKE_THREAD_STATE["status"] = "Hands-Free: Listening to your question..."
                winsound.Beep(880, 150)
                frames, silent_t, total_t = [], 0.0, 0.0
                with sd.InputStream(device=dev, samplerate=sr, channels=ch, dtype="float32") as stream:
                    while total_t < 12.0 and WAKE_THREAD_STATE["enabled"]:
                        data, _ = stream.read(int(0.25 * sr))
                        blk = _to_mono_16k(data, sr)
                        frames.append(blk)
                        total_t += 0.25
                        if float(np.sqrt(np.mean(blk ** 2))) < 0.012:
                            silent_t += 0.25
                            if total_t > 1.2 and silent_t >= 1.6:
                                break
                        else:
                            silent_t = 0.0
                winsound.Beep(520, 120)
                q_audio = np.concatenate(frames)
                if float(np.sqrt(np.mean(q_audio ** 2))) < 0.008:
                    continue
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as qtmp:
                    qpath = qtmp.name
                _save_wav(q_audio, qpath)
                WAKE_THREAD_STATE["status"] = "Hands-Free: Thinking..."
                res = handle_voice_flat(qpath, "handsfree-session", [])
                with _WAKE_LOCK:
                    WAKE_THREAD_STATE["latest"] = res
                    WAKE_THREAD_STATE["version"] += 1
        except Exception as e:
            WAKE_THREAD_STATE["status"] = f"Hands-Free Error: {e}"
            time.sleep(1.5)
    WAKE_THREAD_STATE["status"] = "Hands-Free: Off"

def toggle_wake_mode(enabled):
    WAKE_THREAD_STATE["enabled"] = bool(enabled)
    if enabled:
        t = WAKE_THREAD_STATE["thread"]
        if t is None or not t.is_alive():
            nt = threading.Thread(target=_wake_loop, daemon=True)
            WAKE_THREAD_STATE["thread"] = nt
            nt.start()
        return "Hands-Free: Starting microphone..."
    return "Hands-Free: Off"

def poll_wake_result():
    with _WAKE_LOCK:
        v = WAKE_THREAD_STATE["version"]
        if v == WAKE_THREAD_STATE["last_seen"] or WAKE_THREAD_STATE["latest"] is None:
            return (gr.skip(),) * 10 + (WAKE_THREAD_STATE["status"],)
        WAKE_THREAD_STATE["last_seen"] = v
        res = WAKE_THREAD_STATE["latest"]
    return tuple(res) + (WAKE_THREAD_STATE["status"],)




CUSTOM_CSS += """
/* Deep dark Gemini-inspired background */
.gradio-container {
    background: radial-gradient(circle at 50% 0%, #111827 0%, #050507 60%, #000000 100%) !important;
    color: #f3f4f6 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    max-width: 1050px !important;
    margin: 0 auto !important;
}

/* Clean rounded glass cards */
.gr-box, .gr-form, .gr-panel, .block {
    background: rgba(20, 22, 28, 0.72) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 20px !important;
    backdrop-filter: blur(14px) !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45) !important;
}

/* Glowing Siri/Gemini-style Voice Orb */
.nova-orb-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 20px 0 10px 0;
}

.nova-orb {
    position: relative;
    width: 96px;
    height: 96px;
    border-radius: 50%;
    background: conic-gradient(from 0deg, #3b82f6, #8b5cf6, #ec4899, #22d3ee, #3b82f6);
    box-shadow:
        0 0 28px rgba(99, 102, 241, 0.65),
        0 0 60px rgba(34, 211, 238, 0.35),
        inset 0 0 24px rgba(255, 255, 255, 0.45);
    animation: nova-spin 6s linear infinite, nova-pulse 3s ease-in-out infinite;
    cursor: pointer;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    border: none;
}

.nova-orb::after {
    content: "";
    position: absolute;
    inset: 10px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, rgba(255,255,255,0.85), rgba(139,92,246,0.35) 45%, rgba(5,5,10,0.85) 100%);
    filter: blur(3px);
}

.nova-orb:hover {
    transform: scale(1.08);
    box-shadow:
        0 0 40px rgba(139, 92, 246, 0.85),
        0 0 80px rgba(34, 211, 238, 0.55);
}

.nova-orb-label {
    margin-top: 12px;
    font-size: 0.9rem;
    letter-spacing: 0.04em;
    color: #9ca3af;
}

@keyframes nova-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

@keyframes nova-pulse {
    0%, 100% { filter: brightness(1) saturate(1.1); }
    50% { filter: brightness(1.25) saturate(1.35); }
}

/* Pill-shaped modern buttons */
button.primary, button.secondary {
    border-radius: 9999px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}

button.primary {
    background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 55%, #ec4899 100%) !important;
    border: none !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.45) !important;
}

button.secondary {
    background: rgba(255, 255, 255, 0.06) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    color: #e5e7eb !important;
}

textarea, input[type="text"] {
    background: rgba(10, 12, 18, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 14px !important;
    color: #f9fafb !important;
}

footer { display: none !important; }
"""

with gr.Blocks(title="DriveNova Voice AI", css=CUSTOM_CSS) as demo:
    gr.Markdown(
        "# DriveNova Voice AI Assistant\n"
        f"**Status:** {rag_badge} | **Enhancements:** Voice-Optimized RAG · Guardrails & Escalation · Live Latency & Memory Dashboard"
    )

    gr.HTML("""
    <div class="nova-orb-wrap">
        <button class="nova-orb" type="button" title="Ask DriveNova"
            onclick="document.querySelector('button.primary')?.click()"></button>
        <div class="nova-orb-label">Say <strong>&ldquo;Wake up Nova&rdquo;</strong> or click the orb</div>
    </div>
    """)

    session_state = gr.State(lambda: f"voice-{uuid.uuid4().hex[:8]}")
    history_state = gr.State([])

    with gr.Row():
        audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Speak your question")
    with gr.Row():
        submit_btn = gr.Button("Ask DriveNova", variant="primary")
        with gr.Row():
            wake_toggle = gr.Checkbox(label="Hands-Free Mode ('Wake up Nova')", value=False)
            wake_status = gr.Textbox(label="Wake Word Status", value="Hands-Free: Off", interactive=False)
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


    wake_toggle.change(fn=toggle_wake_mode, inputs=[wake_toggle], outputs=[wake_status])
    _wake_timer = gr.Timer(1.0)
    _wake_timer.tick(
        fn=poll_wake_result,
        outputs=[
            transcript_out, reply_out, rag_out, guard_out, metrics_out,
            audio_out, qr_out, session_state, history_state, history_out,
            wake_status
        ]
    )

if __name__ == "__main__":
    import inspect
    _kw = {"css": CUSTOM_CSS} if "css" in inspect.signature(demo.launch).parameters else {}
    demo.launch(**_kw)




