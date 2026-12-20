"""Scoring service: the trained model behind a small HTTP API, with a cache and a fallback.

    POST /api/predict   {"compound": "flea market", "sentence": "..."}  ->  two scores in 0..5
    GET  /api/health    state of this instance and of the model
    GET  /api/stats     request counters of this instance
    GET  /api/warmup    wait until the model of this instance is loaded (used after a cold start)
    POST /api/admin/model   switch the model off or on for every instance (failure test)
    GET  /              demo page

Every answer names its source: "model", "cache" or "fallback". The fallback is used when the
model is switched off, still loading, overloaded, too slow or broken, so the API keeps answering.

Local run:  cd deploy && MODEL_DIR=../models/onnx uvicorn app:app --port 8000
"""
import asyncio
import json
import os
import re
import shutil
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from text_utils import find_compound, mark_compound

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_REPO = os.environ.get("MODEL_REPO", "omareldeeb123/compartment-en-nn-deberta-v3-base")
MODEL_DIR = os.environ.get("MODEL_DIR", "/tmp/compartment-model")
MODEL_FILE = os.environ.get("MODEL_FILE", "model.onnx")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
MODEL_TIMEOUT_S = float(os.environ.get("MODEL_TIMEOUT_S", "1.5"))   # slower than this -> fallback
LOAD_WAIT_S = float(os.environ.get("LOAD_WAIT_S", "0.6"))          # a cold start may wait this long
WORKERS = int(os.environ.get("MODEL_WORKERS", "2"))                 # parallel model calls per instance
MAX_WAITING = int(os.environ.get("MAX_WAITING", "8"))               # more waiting requests -> fallback
CACHE_SIZE = int(os.environ.get("CACHE_SIZE", "20000"))
BREAKER_ERRORS, BREAKER_SECONDS = 3, 30                             # circuit breaker
MARKERS = ("[TGT]", "[/TGT]")
MAX_LENGTH = 256
LOAD_ATTEMPTS = 30                                                   # one every 20 s
INSTANCE = uuid.uuid4().hex[:8]
STARTED = time.time()


# ----------------------------------------------------------------------------- model
class OnnxModel:
    """Loads the compressed model in a background thread, so the API answers during a cold start."""

    def __init__(self):
        self.ready = threading.Event()
        self.error = None
        self.load_seconds = None
        threading.Thread(target=self._load, daemon=True).start()

    def _fetch(self, name):
        path = os.path.join(MODEL_DIR, name)
        if not os.path.exists(path):
            os.makedirs(MODEL_DIR, exist_ok=True)
            url = f"https://huggingface.co/{MODEL_REPO}/resolve/main/{name}"
            part = f"{path}.{INSTANCE}.part"
            with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            os.replace(part, path)
        return path

    def _load(self):
        for _ in range(LOAD_ATTEMPTS):
            started = time.time()
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                tokenizer = Tokenizer.from_file(self._fetch("tokenizer.json"))
                tokenizer.enable_truncation(max_length=MAX_LENGTH, strategy="only_first")
                tokenizer.no_padding()
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                self.session = ort.InferenceSession(self._fetch(MODEL_FILE), options,
                                                    providers=["CPUExecutionProvider"])
                self.tokenizer = tokenizer
                self.start_id, self.end_id = (tokenizer.token_to_id(m) for m in MARKERS)
                self.load_seconds = round(time.time() - started, 2)
                self.predict("flea market", "We went to the flea market.")   # warm-up
                self.error = None
                self.ready.set()
                return
            except Exception as error:  # the service keeps running on the fallback and tries again
                self.error = repr(error)
                time.sleep(20)

    def predict(self, compound, sentence):
        mod, head = re.split(r"[\s\-]+", compound)
        text = mark_compound(mod, head, sentence, *MARKERS)
        while True:
            ids = self.tokenizer.encode(text, compound).ids
            if self.end_id in ids:
                break
            # Rare: so many tokens before the compound that truncation removed it. Drop half of them.
            left, rest = text.split(MARKERS[0], 1)
            if not left:
                raise ValueError("the marked compound does not fit into the model input")
            text = left[len(left) // 2 + 1:] + MARKERS[0] + rest
        span = np.zeros(len(ids), dtype=np.int64)
        span[ids.index(self.start_id) + 1:ids.index(self.end_id)] = 1
        inputs = {"input_ids": np.array([ids], dtype=np.int64),
                  "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                  "span_mask": span[None, :]}
        scores = self.session.run(None, inputs)[0][0]
        return float(np.clip(scores[0], 0, 5)), float(np.clip(scores[1], 0, 5))


# -------------------------------------------------------------------------- fallback
with open(os.path.join(HERE, "fallback.json")) as f:
    FALLBACK = json.load(f)


def fallback_predict(compound):
    """Scores without the model: the mean human rating of the compound if it was seen in training,
    otherwise the mean rating of each word in the same position, otherwise the overall mean."""
    key = re.sub(r"[\s\-]+", " ", compound.lower())
    if key in FALLBACK["compound"]:
        return tuple(FALLBACK["compound"][key])
    mod, head = key.split(" ", 1)
    return (FALLBACK["modifier"].get(mod, FALLBACK["mean"][0]),
            FALLBACK["head"].get(head, FALLBACK["mean"][1]))


# ------------------------------------------------------------------------ shared flag
try:  # on Vercel the runtime cache is shared by all instances of the function
    from vercel.functions import RuntimeCache
    runtime_cache = RuntimeCache()
except Exception:
    runtime_cache = None


class Switch:
    """Model on/off switch. Shared between instances when a runtime cache exists, local otherwise."""
    KEY = "compartment:model_enabled"

    def __init__(self):
        self.enabled, self.checked = True, 0.0

    def set(self, enabled, minutes):
        self.enabled, self.checked = enabled, time.time()
        if runtime_cache is not None:
            runtime_cache.set(self.KEY, {"enabled": enabled}, {"ttl": int(minutes * 60)})

    def get(self):
        if runtime_cache is not None and time.time() - self.checked > 2:
            self.checked = time.time()
            try:
                value = runtime_cache.get(self.KEY)
                self.enabled = True if value is None else bool(value.get("enabled", True))
            except Exception:
                pass
        return self.enabled


# ------------------------------------------------------------------------------- state
model = OnnxModel()
switch = Switch()
pool = ThreadPoolExecutor(max_workers=WORKERS)
cache = OrderedDict()
counts = {"model": 0, "cache": 0, "fallback": 0}
reasons = {}
latencies = deque(maxlen=2000)
breaker = {"errors": 0, "open_until": 0.0}
waiting = 0


def percentile(values, q):
    return round(float(np.percentile(values, q)), 1) if values else None


async def model_scores(compound, sentence):
    """Return (scores, None) from the model or (None, reason) when the fallback must be used."""
    global waiting
    if not switch.get():
        return None, "model_switched_off"
    if time.time() < breaker["open_until"]:
        return None, "circuit_open"
    if model.error:
        return None, "model_failed_to_load"
    deadline = time.time() + LOAD_WAIT_S
    while not model.ready.is_set():
        if time.time() > deadline or model.error:
            return None, "model_loading"
        await asyncio.sleep(0.1)
    if waiting >= MAX_WAITING:
        return None, "overloaded"
    waiting += 1
    try:
        future = asyncio.get_running_loop().run_in_executor(pool, model.predict, compound, sentence)
        scores = await asyncio.wait_for(future, MODEL_TIMEOUT_S)
        breaker["errors"] = 0
        return scores, None
    except asyncio.TimeoutError:
        return None, "model_timeout"
    except Exception:
        breaker["errors"] += 1
        if breaker["errors"] >= BREAKER_ERRORS:
            breaker["open_until"], breaker["errors"] = time.time() + BREAKER_SECONDS, 0
        return None, "model_error"
    finally:
        waiting -= 1


# --------------------------------------------------------------------------------- API
app = FastAPI(title="Compound compositionality scoring service")


class Query(BaseModel):
    compound: str = Field(min_length=3, max_length=80)
    sentence: str = Field(min_length=1, max_length=2000)


@app.post("/api/predict")
async def predict(query: Query):
    started = time.perf_counter()
    compound, sentence = query.compound.strip(), query.sentence.strip()
    parts = re.split(r"[\s\-]+", compound)
    if len(parts) != 2 or not all(parts):
        raise HTTPException(422, "compound must have two words, for example: flea market")
    key = (compound.lower(), sentence)
    reason = None
    if key in cache:
        cache.move_to_end(key)
        scores, source = cache[key], "cache"
    else:
        scores, reason = await model_scores(compound, sentence)
        if scores is not None:
            source = "model"
            cache[key] = scores
            if len(cache) > CACHE_SIZE:
                cache.popitem(last=False)
        else:
            scores, source = fallback_predict(compound), "fallback"
            reasons[reason] = reasons.get(reason, 0) + 1
    counts[source] += 1
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    latencies.append(elapsed)
    return {"compound": compound, "modifier": round(scores[0], 3), "head": round(scores[1], 3),
            "source": source, "degraded": source == "fallback", "reason": reason,
            "compound_found": find_compound(parts[0], parts[1], sentence) is not None,
            "latency_ms": elapsed, "instance": INSTANCE}


def model_state():
    if not switch.get():
        return "switched_off"
    if model.error:
        return "failed"
    return "ready" if model.ready.is_set() else "loading"


@app.get("/api/health")
def health():
    return {"status": "ok", "model": model_state(), "model_error": model.error,
            "model_load_seconds": model.load_seconds, "instance": INSTANCE,
            "uptime_seconds": round(time.time() - STARTED), "shared_switch": runtime_cache is not None,
            "cpus": os.cpu_count(), "region": os.environ.get("VERCEL_REGION", "local")}


@app.get("/api/warmup")
async def warmup():
    """Keep the instance busy until the model is loaded (at most 25 s), then report its state."""
    deadline = time.time() + 25
    while not model.ready.is_set() and time.time() < deadline:
        await asyncio.sleep(0.2)
    return health()


@app.get("/api/stats")
def stats():
    values = list(latencies)
    return {"instance": INSTANCE, "requests": sum(counts.values()), "by_source": counts,
            "fallback_reasons": reasons, "cache_entries": len(cache), "waiting": waiting,
            "latency_ms_p50": percentile(values, 50), "latency_ms_p95": percentile(values, 95)}


class SwitchRequest(BaseModel):
    enabled: bool
    minutes: float = Field(default=10, gt=0, le=120)   # the switch resets itself after this time


@app.post("/api/admin/model")
def admin_model(request: SwitchRequest, x_admin_token: str = Header(default="")):
    if not ADMIN_TOKEN or x_admin_token != ADMIN_TOKEN:
        raise HTTPException(403, "wrong admin token")
    switch.set(request.enabled, request.minutes)
    return {"model_enabled": request.enabled, "shared": runtime_cache is not None, "instance": INSTANCE}


with open(os.path.join(HERE, "index.html")) as f:
    PAGE = f.read()


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
