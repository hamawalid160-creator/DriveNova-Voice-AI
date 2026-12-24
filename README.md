# DriveNova Voice AI Assistant

A full-local cascading Voice AI assistant for **DriveNova** car rentals, combining Speech-to-Text, Vector RAG, n8n orchestration, LLM reasoning, guardrails, Text-to-Speech, and multimodal QR code generation.

## Architecture Pipeline

    [Microphone] -> [faster-whisper STT] -> [Guardrails & Escalation]
                                                  |
                                                  v
    [RAG: 3 .md Files -> Chunking -> nomic-embed-text] -> [n8n Webhook -> Ollama llama3.1:8b + Memory + Tools]
                                                                        |
                                                                        v
                            [Gradio UI + Latency Dashboard] <- [edge-tts + Clean Text + Booking QR Code]

## Features
- **Full Local Setup:** Python 3.13 venv, faster-whisper (base, int8), Ollama (llama3.1:8b + nomic-embed-text), n8n webhook, and edge-tts (en-US-AriaNeural).
- **Private Knowledge Base (RAG):** 3 custom .md documents chunked into 14 sections with cosine-similarity vector retrieval.
- **Voice-Optimized RAG:** Natural spoken source citations with Markdown stripping and visual source cards.
- **Guardrails & Escalation:** Blocks prompt injection/unauthorized policy overrides and triggers human escalation.
- **Memory & Performance Dashboard:** Per-turn latency breakdown, top RAG similarity score, conversation log, and session reset.
- **Multimodal Output:** Auto-generated scannable Booking/Quote QR Code.

## Quick Setup
1. Start Ollama and pull models: `ollama pull llama3.1:8b` and `ollama pull nomic-embed-text`.
2. Start n8n and activate the webhook at `http://127.0.0.1:5678/webhook/voice-assistant`.
3. Create venv and install packages: `py -3.13 -m venv venv`, activate it, then run `pip install -r requirements.txt` and `pip install "av<19"`.
4. Run `python app.py` and open `http://127.0.0.1:7860`.
