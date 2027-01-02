import time
import wave
import tempfile
import winsound
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from gradio_client import Client, handle_file

# Settings
TARGET_RATE = 16000
WAKE_PHRASES = ["wake up nova", "wakeup nova", "wake up, nova", "hey nova", "wake up noah"]
SILENCE_THRESHOLD = 0.012   # Raise slightly if your room is noisy
SILENCE_DURATION = 1.6      # Seconds of silence to stop recording
MAX_RECORD_SECONDS = 12
GRADIO_URL = "http://127.0.0.1:7860"

def pick_working_mic():
    candidates = [9, 5, 4, 1, None]
    for dev in candidates:
        info = sd.query_devices(dev, "input")
        sr = int(info["default_samplerate"])
        for ch in [1, min(2, max(1, int(info["max_input_channels"])))]:
            try:
                with sd.InputStream(device=dev, samplerate=sr, channels=ch, dtype="float32"):
                    pass
                print(f"Using mic: [{dev}] {info['name']} ({sr} Hz, {ch} ch)")
                return dev, sr, ch
            except Exception as e:
                print(f"  [{dev}] ({sr} Hz, {ch} ch) failed: {e}")
    raise RuntimeError("No working microphone stream found. Check Windows Settings -> Privacy -> Microphone.")

MIC_DEVICE, MIC_RATE, MIC_CHANNELS = pick_working_mic()

print("Loading local wake-word model (tiny.en)...")
whisper = WhisperModel("tiny.en", device="cpu", compute_type="int8")

def to_mono_16k(audio):
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    if MIC_RATE == TARGET_RATE:
        return audio
    num_out = int(len(audio) * TARGET_RATE / MIC_RATE)
    return np.interp(
        np.linspace(0, len(audio) - 1, num_out),
        np.arange(len(audio)),
        audio
    ).astype(np.float32)

def record_chunk(seconds=2.5):
    audio = sd.rec(
        int(seconds * MIC_RATE),
        samplerate=MIC_RATE,
        channels=MIC_CHANNELS,
        dtype="float32",
        device=MIC_DEVICE,
    )
    sd.wait()
    return to_mono_16k(audio)

def save_wav(audio_float32, path):
    pcm16 = np.int16(np.clip(audio_float32, -1.0, 1.0) * 32767)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_RATE)
        wf.writeframes(pcm16.tobytes())

def record_until_silence():
    print("Listening for your question...")
    winsound.Beep(880, 150)  # High beep = ready
    frames = []
    silent_time = 0.0
    block_dur = 0.25
    total_time = 0.0

    with sd.InputStream(device=MIC_DEVICE, samplerate=MIC_RATE, channels=MIC_CHANNELS, dtype="float32") as stream:
        while total_time < MAX_RECORD_SECONDS:
            data, _ = stream.read(int(block_dur * MIC_RATE))
            chunk = to_mono_16k(data)
            frames.append(chunk)
            total_time += block_dur

            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms < SILENCE_THRESHOLD:
                silent_time += block_dur
                if total_time > 1.2 and silent_time >= SILENCE_DURATION:
                    break
            else:
                silent_time = 0.0

    winsound.Beep(520, 120)  # Low beep = processing
    return np.concatenate(frames)

def send_to_drivenova(wav_path):
    try:
        client = Client(GRADIO_URL)
        result = client.predict(
            audio_path=handle_file(wav_path),
            api_name="/handle_voice_flat"
        )
        print("Sent to DriveNova!")
        if isinstance(result, (list, tuple)) and len(result) >= 2:
            print(f"You said: {result[0]}")
            print(f"DriveNova: {result[1]}")
        if isinstance(result, (list, tuple)) and len(result) >= 6 and result[5]:
            import os
            os.startfile(result[5])
    except Exception as e:
        print(f"Error calling DriveNova API: {e}")

def main():
    print("DriveNova wake-word listener active! Say 'Wake up Nova' anytime. (Ctrl+C to stop)")
    while True:
        chunk = record_chunk(2.5)
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if rms < SILENCE_THRESHOLD * 0.7:
            continue

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        save_wav(chunk, wav_path)

        segments, _ = whisper.transcribe(wav_path, language="en", vad_filter=True)
        text = " ".join(s.text for s in segments).strip().lower()
        if not text:
            continue

        if any(phrase in text for phrase in WAKE_PHRASES):
            print(f"\n[WAKE DETECTED]: '{text}'")
            question_audio = record_until_silence()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as qtmp:
                q_path = qtmp.name
            save_wav(question_audio, q_path)
            send_to_drivenova(q_path)
            time.sleep(0.5)

if __name__ == "__main__":
    main()
