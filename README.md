# GateWatch — ANPR Control Dashboard

Multi-lane ANPR dashboard wired to your YOLO weights:

- `models/best.pt` — vehicle detection / classification
- `models/number-plate-yolo26s.pt` — plate detection (+ RapidOCR)

## Run

Terminal 1 — inference API:

```bash
python -m venv .venv
.\.venv\Scripts\pip install -r backend\requirements.txt
.\.venv\Scripts\uvicorn main:app --app-dir backend --reload --port 8000
```

Terminal 2 — dashboard:

```bash
npm install
npm run dev
```

Open http://localhost:5173 → **Live Inference** to upload a frame.

## API

- `GET /models/status` — weight load state
- `POST /infer` — multipart `file` + `lane`
- `GET /passages/live` — passages recorded from live runs
