"""
stt.py — Speech-to-Text Module
Supports:
  1. Mic recording → transcription
  2. Audio file upload → transcription
Primary:  Groq Whisper API  (fast, no GPU needed)
Fallback: HuggingFace Whisper (local, runs on CPU)
"""

import os
import io
import wave
import tempfile
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from enum import Enum

# ── Optional imports (guarded so missing packages give clear errors) ──────────

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except ImportError:
    SOUNDDEVICE_AVAILABLE = False

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    import whisper as hf_whisper          # openai-whisper package
    HF_WHISPER_AVAILABLE = True
except ImportError:
    HF_WHISPER_AVAILABLE = False

try:
    from pydub import AudioSegment        # for mp3 → wav conversion
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False


# ── Config ────────────────────────────────────────────────────────────────────

class STTBackend(Enum):
    GROQ = "groq"
    HUGGINGFACE = "huggingface"


@dataclass
class STTConfig:
    backend: STTBackend = STTBackend.GROQ
    groq_api_key: str = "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"
    groq_model: str = "whisper-large-v3-turbo"
    hf_model: str = "base"
    sample_rate: int = 16000
    record_seconds: int = 5
    language: str = "en"


# ── Result object ─────────────────────────────────────────────────────────────

@dataclass
class STTResult:
    text: str
    backend_used: str
    source: str
    success: bool
    error: str = ""

    def __str__(self):
        if self.success:
            return f"[{self.backend_used}] ({self.source}) -> \"{self.text}\""
        return f"[ERROR] {self.error}"


# ── Core STT class ────────────────────────────────────────────────────────────

class SpeechToText:
    def __init__(self, config: STTConfig = None):
        self.config = config or STTConfig()
        self._groq_client = None
        self._hf_model = None
        self._validate_backend()

    def _validate_backend(self):
        if self.config.backend == STTBackend.GROQ:
            if not GROQ_AVAILABLE:
                raise ImportError("Groq package not installed. Run: pip install groq")
            api_key = self.config.groq_api_key or os.getenv("GROQ_API_KEY", "")
            if not api_key:
                raise ValueError("Groq API key missing. Set GROQ_API_KEY env var or pass it in STTConfig.")
            self._groq_client = Groq(api_key=api_key)
        elif self.config.backend == STTBackend.HUGGINGFACE:
            if not HF_WHISPER_AVAILABLE:
                raise ImportError("openai-whisper not installed. Run: pip install openai-whisper")
            print(f"[STT] Loading HuggingFace Whisper '{self.config.hf_model}' model...")
            self._hf_model = hf_whisper.load_model(self.config.hf_model)
            print("[STT] Model loaded")

    def from_microphone(self, duration: int = None) -> STTResult:
        if not SOUNDDEVICE_AVAILABLE:
            return STTResult(text="", backend_used="", source="microphone", success=False,
                             error="sounddevice not installed. Run: pip install sounddevice")
        duration = duration or self.config.record_seconds
        print(f"[STT] Recording for {duration}s ... speak now!")
        try:
            audio_data = sd.rec(int(duration * self.config.sample_rate),
                                samplerate=self.config.sample_rate, channels=1, dtype="float32")
            sd.wait()
            print("[STT] Recording complete")
        except Exception as e:
            return STTResult(text="", backend_used="", source="microphone", success=False,
                             error=f"Recording failed: {e}")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            _save_wav(tmp_path, audio_data, self.config.sample_rate)
            result = self._transcribe_file(tmp_path, source="microphone")
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        return result

    def from_file(self, file_path: str) -> STTResult:
        path = Path(file_path)
        if not path.exists():
            return STTResult(text="", backend_used="", source="file", success=False,
                             error=f"File not found: {file_path}")
        
        # Normalize everything to clean 16kHz mono WAV using pydub.
        # This protects against Gradio browser mic inputs (WebM/Ogg) that might
        # have missing or wrong file extensions which confuse the Groq SDK.
        wav_path = self._convert_to_wav(file_path)
        actual_path = wav_path if wav_path else file_path

        try:
            result = self._transcribe_file(actual_path, source="file")
        finally:
            if wav_path:
                Path(wav_path).unlink(missing_ok=True)
                
        return result

    def from_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> STTResult:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            result = self._transcribe_file(tmp_path, source="file")
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        return result

    def _transcribe_file(self, file_path: str, source: str) -> STTResult:
        if self.config.backend == STTBackend.GROQ:
            return self._transcribe_groq(file_path, source)
        return self._transcribe_hf(file_path, source)

    def _transcribe_groq(self, file_path: str, source: str) -> STTResult:
        try:
            with open(file_path, "rb") as audio_file:
                response = self._groq_client.audio.transcriptions.create(
                    model=self.config.groq_model,
                    file=audio_file,
                    language=self.config.language,
                    response_format="text",
                    timeout=15,
                )
            return STTResult(text=response.strip(),
                             backend_used=f"Groq/{self.config.groq_model}",
                             source=source, success=True)
        except Exception as e:
            return STTResult(text="", backend_used="Groq", source=source,
                             success=False, error=str(e))

    def _transcribe_hf(self, file_path: str, source: str) -> STTResult:
        try:
            result = self._hf_model.transcribe(file_path, language=self.config.language, fp16=False)
            return STTResult(text=result["text"].strip(),
                             backend_used=f"HuggingFace/whisper-{self.config.hf_model}",
                             source=source, success=True)
        except Exception as e:
            return STTResult(text="", backend_used="HuggingFace", source=source,
                             success=False, error=str(e))

    def _convert_to_wav(self, audio_path: str) -> Optional[str]:
        if not PYDUB_AVAILABLE:
            print("[STT] pydub not available - cannot convert audio. Expect errors if format unsupported.")
            return None
        try:
            audio = AudioSegment.from_file(audio_path)
            audio = audio.set_frame_rate(self.config.sample_rate).set_channels(1)
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            audio.export(tmp.name, format="wav")
            return tmp.name
        except Exception as e:
            print(f"[STT] Audio conversion error ({audio_path}): {e}")
            return None


# ── Utility ───────────────────────────────────────────────────────────────────

def _save_wav(path: str, audio_data: np.ndarray, sample_rate: int):
    audio_int16 = (audio_data * 32767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())


# ── Factory helpers ───────────────────────────────────────────────────────────

def create_groq_stt(api_key: str = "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", language: str = "en") -> SpeechToText:
    config = STTConfig(backend=STTBackend.GROQ, groq_api_key=api_key, language=language)
    return SpeechToText(config)


def create_local_stt(model_size: str = "base", language: str = "en") -> SpeechToText:
    config = STTConfig(backend=STTBackend.HUGGINGFACE, hf_model=model_size, language=language)
    return SpeechToText(config)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== STT Module Test ===")
    print("1. Groq (needs GROQ_API_KEY env var)")
    print("2. Local HuggingFace Whisper")
    choice = input("Choose (1/2): ").strip()
    stt = create_groq_stt() if choice == "1" else create_local_stt()

    print("\na. Record from microphone")
    print("b. Transcribe existing file")
    method = input("Choose (a/b): ").strip().lower()

    if method == "a":
        duration = int(input("Duration in seconds (default 5): ") or 5)
        result = stt.from_microphone(duration=duration)
    else:
        file_path = input("Path to audio file (.wav or .mp3): ").strip()
        result = stt.from_file(file_path)

    print("\n── Result ──────────────────")
    print(result)