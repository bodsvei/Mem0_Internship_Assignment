"""
intent.py — Intent Classification Module
Takes transcribed text → returns structured intent JSON via Ollama (local LLM).
 
Supported intents:
  - create_file      : Create a new file or folder
  - write_code       : Generate and save code to a file
  - summarize        : Summarize provided text
  - general_chat     : Freeform conversation
 
Bonus (compound command support):
  - Returns a LIST of intents if multiple commands are detected in one utterance
"""
 
import os
import json
import re
import requests
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
 
 
# ── Config ────────────────────────────────────────────────────────────────────
 
@dataclass
class IntentConfig:
    ollama_host: str = "http://localhost:11434"
    model: str = "llama3"               # any model you have pulled in Ollama
    temperature: float = 0.0            # 0 = deterministic, better for classification
    timeout: int = 30                   # seconds
 
 
# ── Intent & Result dataclasses ───────────────────────────────────────────────
 
VALID_INTENTS = {"create_file", "write_code", "summarize", "general_chat"}
 
@dataclass
class Intent:
    intent: str                         # one of VALID_INTENTS
    confidence: str = "high"           # high | medium | low
    filename: Optional[str] = None     # for create_file / write_code
    language: Optional[str] = None     # for write_code  (e.g. "python")
    description: Optional[str] = None  # what to write / summarize
    text_to_summarize: Optional[str] = None
    raw_params: Dict[str, Any] = field(default_factory=dict)
 
    def __str__(self):
        parts = [f"intent={self.intent}"]
        if self.filename:   parts.append(f"file={self.filename}")
        if self.language:   parts.append(f"lang={self.language}")
        if self.description: parts.append(f'desc="{self.description[:60]}..."')
        return f"Intent({', '.join(parts)})"
 
 
@dataclass
class ClassificationResult:
    intents: List[Intent]              # supports compound commands (multiple intents)
    raw_text: str                      # original transcribed text passed in
    raw_llm_response: str              # raw JSON string from the LLM
    success: bool
    error: str = ""
 
    @property
    def primary(self) -> Optional[Intent]:
        """Shorthand to get the first (or only) intent."""
        return self.intents[0] if self.intents else None
 
    @property
    def is_compound(self) -> bool:
        return len(self.intents) > 1
 
    def __str__(self):
        if not self.success:
            return f"[ClassificationError] {self.error}"
        labels = " + ".join(i.intent for i in self.intents)
        return f"[Classified] {labels}"
 
 
# ── System prompt ─────────────────────────────────────────────────────────────
 
SYSTEM_PROMPT = """You are an intent classifier. You output ONLY valid JSON — nothing else.
 
Classify the user input into one or more of these intents:
  create_file | write_code | summarize | general_chat
 
JSON schema (respond with exactly this shape):
{"intents":[{"intent":"...","confidence":"high|medium|low","filename":"...or null","language":"...or null","description":"...or null","text_to_summarize":"...or null"}]}
 
--- EXAMPLES (follow these exactly) ---
 
Input: "Create a Python file with a retry function"
Output: {"intents":[{"intent":"write_code","confidence":"high","filename":"retry.py","language":"python","description":"a retry function","text_to_summarize":null}]}
 
Input: "Write a JavaScript function that debounces events and save it as debounce.js"
Output: {"intents":[{"intent":"write_code","confidence":"high","filename":"debounce.js","language":"javascript","description":"a debounce function for events","text_to_summarize":null}]}
 
Input: "Summarize this text and save it to summary.txt"
Output: {"intents":[{"intent":"summarize","confidence":"high","filename":"summary.txt","language":null,"description":null,"text_to_summarize":"this text"},{"intent":"create_file","confidence":"high","filename":"summary.txt","language":null,"description":null,"text_to_summarize":null}]}
 
Input: "What is the difference between a list and a tuple?"
Output: {"intents":[{"intent":"general_chat","confidence":"high","filename":null,"language":null,"description":"What is the difference between a list and a tuple?","text_to_summarize":null}]}
 
Input: "Create a new folder called experiments"
Output: {"intents":[{"intent":"create_file","confidence":"high","filename":"experiments","language":null,"description":"create a folder named experiments","text_to_summarize":null}]}
 
--- END EXAMPLES ---
 
Now classify the next input. Output ONLY the JSON object, nothing else.
"""
 
 
# ── Core classifier ───────────────────────────────────────────────────────────
 
class IntentClassifier:
    """
    Usage:
        clf = IntentClassifier()
        result = clf.classify("Create a Python file with a retry function")
        print(result.primary.intent)      # "write_code"
        print(result.primary.language)    # "python"
        print(result.primary.filename)    # "retry.py"
    """
 
    def __init__(self, config: IntentConfig = None):
        self.config = config or IntentConfig()
        self._check_ollama()
 
    # ── Setup ─────────────────────────────────────────────────────────────────
 
    def _check_ollama(self):
        """Warn (don't crash) if Ollama isn't reachable at startup."""
        try:
            r = requests.get(f"{self.config.ollama_host}/api/tags", timeout=3)
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                print(f"[Intent] Ollama connected. Available models: {models}")
                if not any(self.config.model in m for m in models):
                    print(f"[Intent] WARNING: model '{self.config.model}' not found. "
                          f"Run: ollama pull {self.config.model}")
        except Exception:
            print(f"[Intent] WARNING: Ollama not reachable at {self.config.ollama_host}. "
                  f"Make sure Ollama is running: ollama serve")
 
    # ── Public API ─────────────────────────────────────────────────────────────
 
    def classify(self, text: str) -> ClassificationResult:
        """Classify a transcribed text string into one or more intents."""
        if not text or not text.strip():
            return ClassificationResult(
                intents=[], raw_text=text, raw_llm_response="",
                success=False, error="Empty input text."
            )
 
        raw_response = self._call_ollama(text)
        if raw_response is None:
            # Ollama failed — fall back to rule-based classifier
            print("[Intent] Falling back to rule-based classifier.")
            intents = self._rule_based_classify(text)
            return ClassificationResult(
                intents=intents, raw_text=text,
                raw_llm_response="[ollama unavailable — rule-based fallback]",
                success=True
            )
 
        intents, parse_error = self._parse_response(raw_response, text)
        if parse_error:
            # LLM returned malformed JSON — fallback
            print(f"[Intent] JSON parse failed ({parse_error}). Using rule-based fallback.")
            intents = self._rule_based_classify(text)
 
        return ClassificationResult(
            intents=intents,
            raw_text=text,
            raw_llm_response=raw_response,
            success=True
        )
 
    # ── Ollama call ───────────────────────────────────────────────────────────
 
    def _call_ollama(self, text: str) -> Optional[str]:
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": text}
            ],
            "stream": False,
            "options": {
                "temperature": self.config.temperature
            }
        }
        try:
            r = requests.post(
                f"{self.config.ollama_host}/api/chat",
                json=payload,
                timeout=self.config.timeout
            )
            r.raise_for_status()
            return r.json()["message"]["content"]
        except requests.exceptions.ConnectionError:
            print("[Intent] Cannot connect to Ollama.")
            return None
        except Exception as e:
            print(f"[Intent] Ollama error: {e}")
            return None
 
    # ── JSON parser ───────────────────────────────────────────────────────────
 
    def _parse_response(self, raw: str, original_text: str):
        """Parse LLM JSON response -> list of Intent objects."""
        if not raw or not raw.strip():
            return [], "Empty response from model"
 
        # Log raw so you can debug what the model actually returned
        print(f"[Intent] Raw LLM response: {repr(raw[:300])}")
 
        # 1. Strip markdown fences
        cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
 
        # 2. Extract JSON object even if model wraps it in prose
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
 
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            return [], str(e)
 
        intents = []
        for item in data.get("intents", []):
            intent_str = item.get("intent", "general_chat")
            if intent_str not in VALID_INTENTS:
                intent_str = "general_chat"
 
            intents.append(Intent(
                intent=intent_str,
                confidence=item.get("confidence", "medium"),
                filename=item.get("filename"),
                language=item.get("language"),
                description=item.get("description"),
                text_to_summarize=item.get("text_to_summarize") or original_text,
                raw_params=item
            ))
 
        if not intents:
            intents = [Intent(intent="general_chat", confidence="low",
                               description=original_text)]
 
        return intents, None
 
    # ── Rule-based fallback ───────────────────────────────────────────────────
 
    def _rule_based_classify(self, text: str) -> List[Intent]:
        """Simple keyword fallback when Ollama is unavailable."""
        t = text.lower()
        intents = []
 
        code_keywords   = ["write code", "generate code", "create a function",
                           "python file", "javascript file", "script", "program",
                           "function", "class", "implement"]
        file_keywords   = ["create a file", "make a file", "new file",
                           "create folder", "new folder", "save to", "save as"]
        summ_keywords   = ["summarize", "summary", "sum up", "tldr",
                           "brief", "condense", "overview"]
 
        if any(k in t for k in code_keywords):
            lang = _infer_language(t)
            fname = _infer_filename(t, lang)
            intents.append(Intent(intent="write_code", confidence="medium",
                                   language=lang, filename=fname, description=text))
 
        if any(k in t for k in file_keywords):
            intents.append(Intent(intent="create_file", confidence="medium",
                                   filename=_infer_filename(t, None), description=text))
 
        if any(k in t for k in summ_keywords):
            intents.append(Intent(intent="summarize", confidence="medium",
                                   text_to_summarize=text, description=text))
 
        if not intents:
            intents.append(Intent(intent="general_chat", confidence="low",
                                   description=text))
 
        return intents
 
 
# ── Utility helpers ───────────────────────────────────────────────────────────
 
def _infer_language(text: str) -> Optional[str]:
    lang_map = {
        "python": "python", "py": "python",
        "javascript": "javascript", "js": "javascript",
        "typescript": "typescript", "ts": "typescript",
        "java": "java", "go": "go", "rust": "rust",
        "c++": "cpp", "cpp": "cpp", "c#": "csharp",
        "bash": "bash", "shell": "bash",
        "html": "html", "css": "css", "sql": "sql",
    }
    for keyword, lang in lang_map.items():
        if keyword in text.lower():
            return lang
    return "python"   # default
 
 
def _infer_filename(text: str, language: Optional[str]) -> str:
    ext_map = {
        "python": ".py", "javascript": ".js", "typescript": ".ts",
        "java": ".java", "go": ".go", "rust": ".rs",
        "cpp": ".cpp", "csharp": ".cs", "bash": ".sh",
        "html": ".html", "css": ".css", "sql": ".sql",
    }
    # Try to find a quoted filename in the text
    match = re.search(r'["\']?([\w\-]+\.\w+)["\']?', text)
    if match:
        return match.group(1)
    # Build from language
    ext = ext_map.get(language or "", ".txt")
    return f"output{ext}"
 
 
# ── Factory helpers ───────────────────────────────────────────────────────────
 
def create_classifier(model: str = "llama3",
                      host: str = "http://localhost:11434") -> IntentClassifier:
    return IntentClassifier(IntentConfig(model=model, ollama_host=host))
 
 
# ── Quick test ────────────────────────────────────────────────────────────────
 
if __name__ == "__main__":
    clf = create_classifier()
 
    test_cases = [
        "Create a Python file with a retry function",
        "Summarize this paragraph and save the result to summary.txt",
        "Write a JavaScript function that debounces events",
        "What's the weather like today?",
        "Make a new folder called experiments",
    ]
 
    print("\n=== Intent Classification Test ===\n")
    for text in test_cases:
        result = clf.classify(text)
        print(f"Input : {text}")
        print(f"Result: {result}")
        for i, intent in enumerate(result.intents):
            print(f"  [{i+1}] {intent}")
        print()
 