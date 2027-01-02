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
    r"(speak|talk|connect|transfer)( me)? (to|with) (a |the |someone |somebody )?(human|real person|manager|agent|supervisor|person|representative|specialist)|human agent|live agent|real person",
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


# --- Embedded Hands-Free Wake Word ("Yo Nova") ---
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
_WAKE_PHRASES = ["yo nova", "yo, nova", "you nova", "yo noah", "wakeup nova", "wake up, nova", "hey nova", "wake up noah", "wake up mobile", "wake up, mobile"]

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
        _WAKE_MODEL = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    while WAKE_THREAD_STATE["enabled"]:
        try:
            WAKE_THREAD_STATE["status"] = "Hands-Free: Listening for 'Yo Nova'..."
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
            segs, _ = _WAKE_MODEL.transcribe(wpath, language="en", vad_filter=True, initial_prompt='Yo Nova', beam_size=1)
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

/* DriveNova Smart Voice Assistant — Purple / Pink / Gold Theme */
.gradio-container {
    background:
        radial-gradient(circle at 18% 0%, rgba(232, 175, 195, 0.28) 0%, transparent 42%),
        radial-gradient(circle at 85% 8%, rgba(168, 85, 247, 0.34) 0%, transparent 45%),
        radial-gradient(circle at 50% 95%, rgba(245, 158, 11, 0.14) 0%, transparent 45%),
        linear-gradient(165deg, #2d1b38 0%, #140b1f 42%, #0a0610 100%) !important;
    color: #faf5ff !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    max-width: 1080px !important;
    margin: 0 auto !important;
    padding-top: 10px !important;
}

/* Deep Plum-Black Glass Cards */
.gr-box, .gr-form, .gr-panel, .block {
    background: rgba(19, 13, 27, 0.78) !important;
    border: 1px solid rgba(216, 180, 254, 0.16) !important;
    border-top: 1px solid rgba(244, 184, 218, 0.28) !important;
    border-radius: 24px !important;
    backdrop-filter: blur(18px) !important;
    box-shadow: 0 12px 34px rgba(8, 3, 16, 0.55) !important;
}

/* Hero Welcome Header */
.dn-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 20px 26px;
    border-radius: 26px;
    background: linear-gradient(135deg, rgba(192, 132, 252, 0.24) 0%, rgba(236, 152, 195, 0.16) 55%, rgba(20, 12, 30, 0.85) 100%);
    border: 1px solid rgba(233, 213, 255, 0.24);
    box-shadow: 0 12px 36px rgba(10, 4, 20, 0.48);
    margin-bottom: 10px;
}

.dn-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}

.dn-badge-icon {
    width: 48px;
    height: 48px;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    background: linear-gradient(135deg, #a855f7 0%, #ec4899 60%, #fbbf24 100%);
    box-shadow: 0 0 24px rgba(168, 85, 247, 0.55);
}

.dn-title {
    font-size: 1.4rem;
    font-weight: 800;
    letter-spacing: 0.01em;
    color: #ffffff;
    line-height: 1.15;
}

.dn-title span {
    background: linear-gradient(90deg, #f0abfc, #fcd34d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.dn-sub {
    font-size: 0.82rem;
    color: #e9d5ff;
    opacity: 0.85;
    margin-top: 3px;
}

.dn-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #fef3c7;
    background: rgba(251, 191, 36, 0.14);
    border: 1px solid rgba(252, 211, 77, 0.38);
}

.dn-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #fbbf24;
    box-shadow: 0 0 10px #fbbf24;
    animation: dn-blink 2s ease-in-out infinite;
}

@keyframes dn-blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* Swirling Voice Assistant Orb */
.nova-orb-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 20px 0 8px 0;
}

.dn-ring {
    position: relative;
    width: 126px;
    height: 126px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    background: conic-gradient(from 0deg, #a855f7, #3b82f6, #ec4899, #fbbf24, #a855f7);
    animation: dn-spin 7s linear infinite;
    box-shadow:
        0 0 38px rgba(168, 85, 247, 0.55),
        0 0 70px rgba(236, 72, 153, 0.28);
    padding: 4px;
}

.nova-orb {
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 50%;
    background:
        radial-gradient(circle at 30% 28%, rgba(252, 211, 77, 0.65) 0%, transparent 40%),
        radial-gradient(circle at 70% 72%, rgba(59, 130, 246, 0.85) 0%, transparent 50%),
        radial-gradient(circle at 50% 50%, #7e22ce 0%, #1e1033 78%);
    border: 2px solid rgba(255, 255, 255, 0.35);
    box-shadow: inset 0 0 26px rgba(255, 255, 255, 0.3);
    color: #ffffff;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    animation: dn-counter-spin 7s linear infinite;
    font-family: inherit;
}

.nova-orb:hover {
    transform: scale(1.06);
    box-shadow:
        inset 0 0 32px rgba(255, 255, 255, 0.45),
        0 0 42px rgba(236, 72, 153, 0.65);
}

.dn-orb-kicker {
    font-size: 0.6rem;
    letter-spacing: 0.18em;
    color: #fde68a;
    font-weight: 700;
}

.dn-orb-main {
    font-size: 0.92rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    color: #ffffff;
    margin-top: 2px;
}

.nova-orb-label {
    margin-top: 12px;
    font-size: 0.88rem;
    color: #e9d5ff;
}

.nova-orb-label strong {
    color: #fde68a;
}

/* Quick Action Chips */
.dn-chips {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin-top: 12px;
}

.dn-chip {
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #f3e8ff;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(233, 213, 255, 0.2);
}

@keyframes dn-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

@keyframes dn-counter-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(-360deg); }
}

/* Pill Buttons */
button.primary, button.secondary {
    border-radius: 9999px !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s ease !important;
}

button.primary {
    background: linear-gradient(135deg, #9333ea 0%, #db2777 58%, #f59e0b 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.25) !important;
    box-shadow: 0 6px 24px rgba(168, 85, 247, 0.5) !important;
    color: #ffffff !important;
}

button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 30px rgba(236, 72, 153, 0.65) !important;
}

button.secondary {
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid rgba(233, 213, 255, 0.22) !important;
    color: #f3e8ff !important;
}

textarea, input[type="text"] {
    background: rgba(14, 8, 22, 0.88) !important;
    border: 1px solid rgba(216, 180, 254, 0.22) !important;
    border-radius: 16px !important;
    color: #faf5ff !important;
}

footer { display: none !important; }

"""

with gr.Blocks(title="DriveNova Voice AI", css=CUSTOM_CSS) as demo:
    gr.Markdown(
        "# DriveNova Voice AI Assistant\n"
        f"**Status:** {rag_badge} | **Enhancements:** Voice-Optimized RAG · Guardrails & Escalation · Live Latency & Memory Dashboard"
    )
    gr.HTML("""
    <div class="dn-hero">
        <div class="dn-brand">
            <div class="dn-badge-icon">&#x1F698;</div>
            <div>
                <div class="dn-title">Drive<span>Nova</span> Smart Voice</div>
                <div class="dn-sub">Your AI Car Rental Journey Starts Here &bull; Instant Quotes &amp; RAG</div>
            </div>
        </div>
        <div class="dn-status"><span class="dn-dot"></span> ASSISTANT ONLINE</div>
    </div>
    <div class="nova-orb-wrap">
        <div class="dn-ring">
            <button class="nova-orb" type="button" title="Ask DriveNova"
                onclick="document.querySelector('button.primary')?.click()">
                <span class="dn-orb-kicker">VOICE</span>
                <span class="dn-orb-main">NOVA</span>
            </button>
        </div>
        <div class="nova-orb-label">Say <strong>&ldquo;Yo Nova&rdquo;</strong> or tap the orb to talk</div>
        <div class="dn-chips">
            <span class="dn-chip">&#x1F3A4; Book by Voice</span>
            <span class="dn-chip">&#x1F697; Luxury Sedans</span>
            <span class="dn-chip">&#x1F699; Compact SUVs</span>
            <span class="dn-chip">&#x26A1; Electric Fleet</span>
            <span class="dn-chip">&#x1F4B3; Instant Quote</span>
        </div>
    </div>
    """)

    session_state = gr.State(lambda: f"voice-{uuid.uuid4().hex[:8]}")
    history_state = gr.State([])

    with gr.Row():
        audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Speak your question")
    with gr.Row():
        submit_btn = gr.Button("Ask DriveNova", variant="primary")
        with gr.Row():
            wake_toggle = gr.Checkbox(label="Hands-Free Mode ('Yo Nova')", value=False)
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





