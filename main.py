"""Bikol -> English translation API (FastAPI).

Run:   uvicorn main:app --host 0.0.0.0 --port 8000
Test UI without the model (no GPU needed):   MOCK=1 uvicorn main:app --port 8000
"""
import math
import os
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
BASE_MODEL = os.getenv("BASE_MODEL", "facebook/nllb-200-distilled-600M")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", str(BASE_DIR / "adapter" / "best"))  # local folder or a Hugging Face repo id
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "feedback.db"))
NUM_BEAMS = int(os.getenv("NUM_BEAMS", "4"))      # 1 = greedy (faster), 4 = beam search (slightly better)
MOCK = os.getenv("MOCK") == "1"
MAX_LEN = 64
MAX_CHARS = 600
MAX_SENTENCES = 8

SOURCE_LANGS = {"bcl_North": "north", "bcl_South": "south"}   # API code -> dialect tag used in training
TARGET_LANGS = {"eng_Latn"}


class Translator:
    """Loads NLLB + the LoRA adapter, merges them and keeps the model in fp16 on the GPU."""

    def __init__(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL, src_lang="tgl_Latn", tgt_lang="eng_Latn")
        base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
        model = PeftModel.from_pretrained(base, ADAPTER_PATH).merge_and_unload()
        if self.device == "cuda":
            model = model.half()
        self.model = model.to(self.device).eval()
        self.eng_id = self.tok.convert_tokens_to_ids("eng_Latn")
        self.translate_sentence("Madyag na aga.", "north")   # warm-up so the first user is not slow

    def translate_sentence(self, text: str, dialect: str):
        torch = self.torch
        enc = self.tok(f"{dialect}: {text}", return_tensors="pt", truncation=True, max_length=MAX_LEN).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, forced_bos_token_id=self.eng_id, num_beams=NUM_BEAMS,
                                      max_new_tokens=MAX_LEN, return_dict_in_generate=True, output_scores=True)
        result = self.tok.decode(out.sequences[0], skip_special_tokens=True)
        if NUM_BEAMS > 1:
            logprob = float(out.sequences_scores[0])            # length-normalised log-probability
        else:
            ts = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
            logprob = float(ts[0].mean())
        return result, max(0.0, min(1.0, math.exp(logprob)))


class MockTranslator:
    device = "mock"

    def translate_sentence(self, text: str, dialect: str):
        return f"[MOCK {dialect}] {text}", 0.5


def split_sentences(text: str):
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]
    return parts[:MAX_SENTENCES]


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            source_text TEXT NOT NULL, source_lang TEXT, target_lang TEXT,
            model_output TEXT, suggested_translation TEXT, comment TEXT)""")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.translator = MockTranslator() if MOCK else Translator()
    yield


app = FastAPI(title="Bikol NMT API", version="1.0", lifespan=lifespan)


class TranslateRequest(BaseModel):
    source_text: str
    source_lang: str
    target_lang: str = "eng_Latn"


class FeedbackRequest(BaseModel):
    source_text: str
    source_lang: str = ""
    target_lang: str = "eng_Latn"
    model_output: str = ""
    suggested_translation: str = ""
    comment: str = ""


def error(status_code: int, message: str):
    return JSONResponse(status_code=status_code, content={"status": "error", "message": message})


@app.post("/api/v1/translate")
def translate(req: TranslateRequest):
    text = req.source_text.strip()
    if not text:
        return error(400, "source_text is empty.")
    if len(text) > MAX_CHARS:
        return error(400, f"source_text is too long (max {MAX_CHARS} characters).")
    if req.source_lang not in SOURCE_LANGS:
        return error(400, f"Unsupported source_lang. Use one of: {sorted(SOURCE_LANGS)}")
    if req.target_lang not in TARGET_LANGS:
        return error(400, f"Unsupported target_lang. Use one of: {sorted(TARGET_LANGS)}")

    t0 = time.perf_counter()
    outputs, confs = [], []
    for sentence in split_sentences(text):
        out, conf = app.state.translator.translate_sentence(sentence, SOURCE_LANGS[req.source_lang])
        outputs.append(out)
        confs.append(conf)
    latency = (time.perf_counter() - t0) * 1000
    return {"status": "success",
            "translated_text": " ".join(outputs),
            "confidence_score": round(sum(confs) / len(confs), 2),
            "inference_latency_ms": round(latency)}


@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest):
    if not req.source_text.strip():
        return error(400, "source_text is empty.")
    with db() as c:
        c.execute("""INSERT INTO feedback (source_text, source_lang, target_lang, model_output, suggested_translation, comment)
                     VALUES (?, ?, ?, ?, ?, ?)""",
                  (req.source_text.strip()[:MAX_CHARS], req.source_lang, req.target_lang,
                   req.model_output[:MAX_CHARS * 2], req.suggested_translation.strip()[:MAX_CHARS * 2], req.comment.strip()[:1000]))
    return {"status": "success", "message": "Thank you. Your report was saved."}


@app.get("/api/v1/health")
def health():
    t = getattr(app.state, "translator", None)
    return {"status": "ok", "model_loaded": t is not None, "device": getattr(t, "device", None), "num_beams": NUM_BEAMS}


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "web" / "index.html")


app.mount("/static", StaticFiles(directory=BASE_DIR / "web"), name="static")
