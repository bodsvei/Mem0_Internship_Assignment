# Voice-Controlled Local AI Agent

A fully local computing interface that leverages cutting-edge STT (Speech-To-Text) and language models to understand acoustic commands and automate local tasks directly on your workstation. Designed specifically to run intent-classifiers via local LLMs (`ollama`) while handling tasks spanning code generation to file creation.

## Features

- **Robust STT Backend:** Transcribes voice utilizing Groq's high-speed Whisper APIs or HuggingFace's local Whisper models.
- **Native Live Recording:** Captures high-fidelity `.wav` audio natively on the backend via the system microphone (via `sounddevice`), resolving typical browser-level WebM/Ogg WebRTC inconsistencies.
- **Intent Classification Pipeline:** Maps parsed acoustic streams into structured action plans (Intents) via local LLMs (`ollama`), capable of catching compound instructions.
- **Tool Execution:** Executes validated commands instantly onto the local workstation.

## Setup & Installation

### 1. Requirements

You can install all required Python libraries via pip:
```bash
pip install -r requirements.txt
```

**Note:** For the intent classifier to work locally, you must install [Ollama](https://ollama.com/) and have the application running locally with your necessary models.
```bash
ollama serve
ollama pull mistral:latest
ollama pull llama3
```

### 2. Configuration & API Keys

Set your Groq capabilities up if you plan to use Groq's APIs over the HuggingFace fallback:
```bash
export GROQ_API_KEY="your_api_key_here"
```

## Usage

Run the web user interface locally:
```bash
python3 app.py
```
Open `http://127.0.0.1:7860` in your web browser. You can record commands from the native System Mic button—or seamlessly fallback to audio upload.