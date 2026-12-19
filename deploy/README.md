# Scoring service (cloud deployment)

The trained model behind an HTTP API, with a cache and a fallback. It is the model component of
the hypothetical startup described in the bonus design document.

Live: https://literallens.vercel.app (demo page) · `POST /api/predict` · `GET /api/health` · `GET /api/stats` · `GET /api/warmup`

```bash
curl -X POST https://literallens.vercel.app/api/predict -H 'content-type: application/json' \
  -d '{"compound": "night owl", "sentence": "My brother is a night owl and never sleeps before three."}'
```

The answer holds the two scores (0 to 5) and where they came from: `model`, `cache` or `fallback`.

## Files

| File | Purpose |
|---|---|
| `app.py` | The service (FastAPI). Loads the model in the background, caches answers, falls back when the model cannot answer |
| `index.html` | Demo page |
| `fallback.json` | Fallback table: mean rating per compound, per modifier and per head, built by `build_fallback.py` |
| `export_onnx.py` | Converts `models/seed42/model.pt` to a 271 MB ONNX file and compares it with the PyTorch model |
| `text_utils.py` | Copy of `src/text_utils.py` (the deployed folder cannot import from `src/`) |
| `loadtest/locustfile.py`, `loadtest/analyze.py` | Load test and its summary |
| `loadtest/results/` | Raw load-test data, summaries and graphs |
| `requirements.txt`, `vercel.json` | Dependencies and settings of the deployed function |

## How it is built

1. `python src/train_final.py --seeds 42` trains the model (`models/seed42/model.pt`, 0.7 GB).
2. `python deploy/export_onnx.py --upload <user>/<model-repo>` converts it to ONNX and uploads
   `model.onnx` and `tokenizer.json` to a Hugging Face model repository.
3. The folder `deploy/` is deployed as a Vercel project (framework FastAPI, root directory `deploy`,
   environment variables `MODEL_REPO` and `ADMIN_TOKEN`). The service does not need PyTorch: it uses
   `onnxruntime` and `tokenizers`, so the function stays small and starts fast.
4. On a cold start an instance downloads the model into `/tmp` and loads it in a background thread.
   Until the model is ready, requests get the fallback answer.

## Run it locally

```bash
pip install fastapi uvicorn onnxruntime tokenizers numpy
python deploy/export_onnx.py --weights models/seed42/model.pt --out models/onnx
cd deploy && MODEL_DIR=../models/onnx ADMIN_TOKEN=test uvicorn app:app --port 8000
```

## When the model cannot answer

| Situation | What the service does | `reason` in the answer |
|---|---|---|
| Model switched off (`POST /api/admin/model`) | fallback | `model_switched_off` |
| Model still loading after a cold start | waits up to 0.6 s, then fallback (`GET /api/warmup` waits for the model) | `model_loading` |
| Model file cannot be loaded | fallback, new attempt every 20 s | `model_failed_to_load` |
| More than 8 requests waiting for the model on one instance | fallback at once (load shedding) | `overloaded` |
| One prediction takes longer than 1.5 s | fallback | `model_timeout` |
| Three model errors in a row | fallback for 30 s (circuit breaker), then a new attempt | `circuit_open` |

The fallback answers with the mean human rating of the compound when it is in the training data,
otherwise with the mean rating of its modifier and of its head, otherwise with the overall mean.
For compounds that were never seen, this reaches a Spearman correlation of 0.259 (modifier) and
0.399 (head) in the same cross-validation as the model (0.599 and 0.617 for one model).

## Load test

```bash
pip install locust matplotlib
OUT=deploy/loadtest/results/steps.csv STEPS=5,10,20,40,80,160 \
  locust -f deploy/loadtest/locustfile.py --headless --host https://literallens.vercel.app
python deploy/loadtest/analyze.py steps deploy/loadtest/results/steps.csv
```

The failure test (the model is switched off during the run) and all results are described in the
design document.
