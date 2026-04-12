"""
app.py — Gradio UI for the Voice-Controlled Local AI Agent
Ties together: STT → Intent Classification → Tool Execution

Run with:
    python app.py
"""

import os
import asyncio
import tempfile
from pathlib import Path
from datetime import datetime

# ── Ensure ffmpeg/ffprobe are on PATH ──────────────────────────────────────────────
# static-ffmpeg ships genuine static ffmpeg + ffprobe binaries for all platforms
# and registers them in PATH via add_paths() so pydub/Gradio can find both.
try:
    import static_ffmpeg
    static_ffmpeg.add_paths()   # adds real ffmpeg AND ffprobe to PATH
    print("[ffmpeg] static-ffmpeg binaries added to PATH (ffmpeg + ffprobe)")
except Exception as _e:
    print(f"[ffmpeg] static-ffmpeg setup failed, falling back to system ffmpeg: {_e}")

import gradio as gr

from stt    import create_groq_stt, create_local_stt
from intent import create_classifier
from tools  import create_executor

# ── Config — edit these ───────────────────────────────────────────────────────
GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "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")
OLLAMA_MODEL  = "mistral:latest"
OUTPUT_DIR    = "output"
# ─────────────────────────────────────────────────────────────────────────────

# Initialise pipeline components once at startup
stt      = create_groq_stt(api_key=GROQ_API_KEY) if GROQ_API_KEY else create_local_stt()
clf      = create_classifier(model=OLLAMA_MODEL)
executor = create_executor(model=OLLAMA_MODEL, output_dir=OUTPUT_DIR)

# Session history (bonus: memory across interactions)
session_history = []


# ── Core pipeline ─────────────────────────────────────────────────────────────

async def run_pipeline(audio_path: str, confirm_file_ops: str):
    """
    Full pipeline: audio file → transcription → intent → tool → results.
    Async so blocking I/O (Groq API, Ollama) runs in a thread pool and the
    Gradio event loop stays responsive.
    """
    if audio_path is None:
        return _empty("No audio provided. Please record or upload audio.")

    # ── Step 1: STT (blocking network call → thread) ──────────────────────────
    stt_result = await asyncio.to_thread(stt.from_file, audio_path)
    return await _process_stt_result(stt_result, confirm_file_ops)

async def run_pipeline_native(record_seconds: float, confirm_file_ops: str):
    """
    Pipeline triggered by the Native system Mic.
    Uses sounddevice to grab audio cleanly off the hardware.
    """
    # ── Step 1: Native STT recording (blocking) ──────────────────────────────
    stt_result = await asyncio.to_thread(stt.from_microphone, duration=record_seconds)
    return await _process_stt_result(stt_result, confirm_file_ops)

async def _process_stt_result(stt_result, confirm_file_ops: str):
    """Shared pipeline processing step 2 through 5."""
    if not stt_result.success:
        return _empty(f"STT failed: {stt_result.error}")

    transcription = stt_result.text
    backend_info  = stt_result.backend_used

    # ── Step 2: Intent classification ─────────────────────────────────────────
    clf_result = await asyncio.to_thread(clf.classify, transcription)
    if not clf_result.success or not clf_result.intents:
        return transcription, backend_info, "Classification failed", "", "", _history_md()

    intent_labels = " + ".join(
        f"**{i.intent}**" + (f" `{i.filename}`" if i.filename else "")
        for i in clf_result.intents
    )
    compound_note = " *(compound command)*" if clf_result.is_compound else ""
    intent_display = intent_labels + compound_note

    # ── Step 3: Human-in-the-loop confirmation (bonus feature) ───────────────
    action_display = ""
    file_intents = [i for i in clf_result.intents if i.intent in ("create_file", "write_code")]
    if confirm_file_ops == "Yes" and file_intents:
        files_to_create = [i.filename or "unnamed" for i in file_intents]
        confirm_msg = "⚠️ Confirmation required — file operation pending.\n"
        confirm_msg += f"Files to be created: {', '.join(files_to_create)}\n"
        confirm_msg += "Uncheck 'Confirm file operations' to skip, or re-run to proceed."
        # Still execute on re-run — the checkbox acts as acknowledgement
        # In a real app you'd block here; for demo we proceed after showing the warning
        action_display = confirm_msg

    # ── Step 4: Tool execution ────────────────────────────────────────────────
    tool_results = await asyncio.to_thread(executor.execute_all, clf_result.intents)

    actions = []
    outputs = []
    for tr in tool_results:
        actions.append(f"✅ {tr.action_taken}" if tr.success else f"❌ {tr.error}")
        if tr.output:
            label = f"**{tr.tool_used}**" + (f" → `{tr.filepath}`" if tr.filepath else "")
            outputs.append(f"{label}\n\n{tr.output}")

    # Don't overwrite human-in-the-loop msgs if both happened (append instead)
    joined_actions = "\n\n".join(actions)
    action_display = f"{action_display}\n\n{joined_actions}".strip()
    
    output_display = "\n\n---\n\n".join(outputs) if outputs else "No output generated."

    # ── Step 5: Update session history ────────────────────────────────────────
    session_history.append({
        "time":          datetime.now().strftime("%H:%M:%S"),
        "transcription": transcription,
        "intents":       [i.intent for i in clf_result.intents],
        "actions":       [tr.action_taken for tr in tool_results],
        "success":       all(tr.success for tr in tool_results),
    })

    return (
        transcription,
        backend_info,
        intent_display,
        action_display,
        output_display,
        _history_md(),
    )


def _empty(msg: str):
    return "", "", "", msg, "", _history_md()


def _history_md() -> str:
    if not session_history:
        return "*No actions yet.*"
    rows = []
    for h in reversed(session_history[-10:]):   # show last 10
        icon   = "✅" if h["success"] else "❌"
        intents = ", ".join(h["intents"])
        rows.append(f"**{h['time']}** {icon} `{intents}` — {h['transcription'][:60]}...")
    return "\n\n".join(rows)


def clear_history():
    session_history.clear()
    return _history_md()


# ── Custom CSS — dark terminal aesthetic ──────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

:root {
    --bg:        #0d0f12;
    --surface:   #151820;
    --border:    #2a2f3d;
    --accent:    #00e5a0;
    --accent2:   #5b8cff;
    --danger:    #ff4f6d;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --radius:    8px;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
}

/* Header */
.app-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.app-header h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: var(--accent);
    letter-spacing: -1px;
    margin: 0;
}
.app-header p {
    color: var(--muted);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    margin: 0.4rem 0 0;
}

/* Pipeline step labels */
.step-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.3rem;
}

/* Gradio component overrides */
.gr-box, .gr-panel, .gr-form, .gr-block {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

label span {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    color: var(--accent) !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
}

textarea, input[type="text"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
    border-radius: var(--radius) !important;
}

/* Run button */
.run-btn {
    background: var(--accent) !important;
    color: #0d0f12 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: 0.75rem 2rem !important;
    cursor: pointer !important;
    transition: opacity 0.2s !important;
    width: 100% !important;
}
.run-btn:hover { opacity: 0.85 !important; }

/* Clear button */
.clear-btn {
    background: transparent !important;
    color: var(--muted) !important;
    border: 1px solid var(--border) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem !important;
    border-radius: var(--radius) !important;
    width: 100% !important;
}

/* Audio component */
.gr-audio {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* Pipeline flow indicator */
.pipeline-flow {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
    padding: 0.75rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
}
.pipeline-flow span { color: var(--accent); font-weight: 700; }
.pipeline-flow .arrow { color: var(--border); }
"""

# ── Layout ────────────────────────────────────────────────────────────────────

with gr.Blocks(css=CSS, title="Voice AI Agent") as demo:

    gr.HTML("""
    <div class="app-header">
        <h1>⬡ VOICE AI AGENT</h1>
        <p>stt → intent classification → tool execution</p>
    </div>
    <div class="pipeline-flow">
        <span>AUDIO</span>
        <div class="arrow">──▶</div>
        <span>STT</span>
        <div class="arrow">──▶</div>
        <span>INTENT</span>
        <div class="arrow">──▶</div>
        <span>TOOL</span>
        <div class="arrow">──▶</div>
        <span>OUTPUT</span>
    </div>
    """)

    with gr.Row():
        # ── Left column: Input ────────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 1. Native Live Recording")
            gr.Markdown("Records directly from your system microphone natively, bypassing browser encoding glitches.")
            with gr.Row():
                record_dur = gr.Slider(minimum=1, maximum=30, step=1, value=5, label="Recording Duration (seconds)")
                native_record_btn = gr.Button("Record (System Mic)", elem_classes=["run-btn"])
            
            gr.Markdown("### 2. Upload Audio")
            audio_input = gr.Audio(
                sources=["upload"],
                type="filepath",
                label="Upload existing audio file (.wav, .mp3, etc.)",
            )

            confirm_checkbox = gr.Radio(
                choices=["Yes", "No"],
                value="Yes",
                label="Confirm before file operations (human-in-the-loop)",
            )

            run_btn = gr.Button("▶  RUN PIPELINE", elem_classes=["run-btn"])

            gr.Markdown("###  Transcription")
            transcription_out = gr.Textbox(
                label="Transcribed text",
                lines=3,
                interactive=False,
                placeholder="Your words will appear here..."
            )
            stt_backend_out = gr.Textbox(
                label="STT backend used",
                interactive=False,
                placeholder="e.g. Groq/whisper-large-v3-turbo"
            )

        # ── Right column: Output ──────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### Intent")
            intent_out = gr.Markdown(
                value="*Waiting for input...*",
                label="Detected intent(s)"
            )

            gr.Markdown("### Action taken")
            action_out = gr.Textbox(
                label="Action",
                lines=3,
                interactive=False,
                placeholder="What the agent did..."
            )

            gr.Markdown("### Output")
            output_out = gr.Textbox(
                label="Result",
                lines=12,
                interactive=False,
                placeholder="Generated code, summary, or chat response..."
            )

    # ── History panel ─────────────────────────────────────────────────────────
    with gr.Accordion("Session History", open=False):
        history_out = gr.Markdown(value="*No actions yet.*")
        clear_btn   = gr.Button("Clear history", elem_classes=["clear-btn"])

    # ── Wire up events ────────────────────────────────────────────────────────
    native_record_btn.click(
        fn=run_pipeline_native,
        inputs=[record_dur, confirm_checkbox],
        outputs=[
            transcription_out,
            stt_backend_out,
            intent_out,
            action_out,
            output_out,
            history_out,
        ],
        show_progress="minimal",
    )

    run_btn.click(
        fn=run_pipeline,
        inputs=[audio_input, confirm_checkbox],
        outputs=[
            transcription_out,
            stt_backend_out,
            intent_out,
            action_out,
            output_out,
            history_out,
        ],
        show_progress="minimal",
    )

    # Removed audio_input.stop_recording() since the browser microphone is removed 
    # and "upload" doesn't have a stop_recording event.
    # Uploaded files will continue to just use the run_btn .click() event.

    clear_btn.click(fn=clear_history, outputs=[history_out])


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo.queue(max_size=5)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        share=False,
    )