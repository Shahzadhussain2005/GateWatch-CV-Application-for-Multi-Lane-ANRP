"""GateWatch inference API — vehicle YOLO (best.pt) + plate YOLO + OCR."""

from __future__ import annotations

import asyncio
import random
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import inference
from lane_stream import PLAYBACK_SPEED, lane4, load_engine as load_lane4_engine

app = FastAPI(title="GateWatch Inference", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory live passages — plates/classes from real detections only
live_passages: list[dict[str, Any]] = []
_passage_seq = 0
_lane_rr = 0  # MVP: spread detections across lanes 1–5


def _record_passage(event: dict[str, Any]) -> None:
    """Register a confirmed plate. Lane + exit/dwell are MVP placeholders."""
    global _passage_seq, _lane_rr
    plate = (event.get("plate") or "").strip().upper()
    if not plate or plate in ("PENDING", "NONE", "N/A"):
        return  # never log empty / dummy plates

    _passage_seq += 1
    _lane_rr = (_lane_rr % 5) + 1
    lane = _lane_rr

    entered_raw = event.get("enteredAt") or datetime.now(timezone.utc).isoformat()
    try:
        entered_dt = datetime.fromisoformat(entered_raw.replace("Z", "+00:00"))
    except ValueError:
        entered_dt = datetime.now(timezone.utc)
        entered_raw = entered_dt.isoformat()

    # MVP dummy occupancy: ~55% already exited with a realistic dwell
    exited_at = None
    status = "on-site"
    if random.random() < 0.55:
        dwell_min = random.randint(14, 110)
        exited_at = (entered_dt + timedelta(minutes=dwell_min)).isoformat()
        status = "exited"

    passage = {
        "id": f"L-{_passage_seq:04d}",
        "plate": plate,
        "vehicleClass": event.get("vehicleClass") or "Sedan",
        "lane": lane,
        "enteredAt": entered_raw,
        "exitedAt": exited_at,
        "status": status,
        "confidence": float(event.get("confidence") or 0),
        "source": event.get("source") or "live",
        "sourceLane": 4,
    }
    live_passages.insert(0, passage)
    live_passages[:] = live_passages[:500]


@app.on_event("startup")
def startup() -> None:
    # Skip dual OpenVINO/YOLO at boot — it steals CPU from Lane 4 (~4–5 FPS).
    # /infer still loads lazily on first upload.
    print("[startup] Dual-YOLO deferred (load on /infer). Preloading Lane 4 engine…")
    try:
        load_lane4_engine()
    except Exception as exc:
        print(f"[startup] Lane4 vehicle1 engine failed: {exc}")


@app.get("/health")
def health() -> dict[str, Any]:
    lane = lane4.status()
    return {
        "ok": True,
        "models": inference.status,
        "livePassages": len(live_passages),
        "lane4": lane,
        "lane4Backend": "vehicle1",
        "playbackSpeed": PLAYBACK_SPEED,
    }


@app.get("/models/status")
def models_status() -> dict[str, Any]:
    return inference.status


@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    lane: int = Form(1),
    record: bool = Form(True),
) -> dict[str, Any]:
    if not inference.status.get("vehicle_loaded") or not inference.status.get(
        "plate_loaded"
    ):
        try:
            inference.load_models()
        except Exception as exc:
            raise HTTPException(503, detail=f"Models not loaded: {exc}") from exc
    if not inference.status.get("vehicle_loaded") or not inference.status.get(
        "plate_loaded"
    ):
        raise HTTPException(503, detail="Models not loaded")
    data = await file.read()
    if not data:
        raise HTTPException(400, detail="Empty upload")
    try:
        result = inference.run_frame(data, lane=lane)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, detail=f"Inference failed: {exc}") from exc

    passage = None
    if record and (result.get("vehicle") or result.get("plate")):
        vehicle = result.get("vehicle") or {}
        plate = result.get("plate") or {}
        event = {
            "lane": lane,
            "vehicleClass": vehicle.get("vehicleClass") or "Sedan",
            "plate": plate.get("plate") or "PENDING",
            "confidence": float(
                vehicle.get("confidence") or plate.get("confidence") or 0
            ),
            "source": "live",
        }
        _record_passage(event)
        passage = live_passages[0]

    return {
        "result": result,
        "passage": passage,
        "recordedAt": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/passages/live")
def get_live_passages() -> dict[str, Any]:
    return {"passages": live_passages}


@app.delete("/passages/live")
def clear_live_passages() -> dict[str, str]:
    live_passages.clear()
    return {"status": "cleared"}


@app.get("/lanes/4/status")
def lane4_status() -> dict[str, Any]:
    return lane4.status()


@app.post("/lanes/4/start")
def lane4_start(
    show_window: bool = False,
    playback_speed: float = PLAYBACK_SPEED,
    clear_passages: bool = True,
) -> dict[str, Any]:
    """Start Lane 4 using vehicle1.py pipeline (2× playback, band OCR)."""
    try:
        if clear_passages:
            live_passages.clear()
        return lane4.start(
            on_passage=_record_passage,
            show_window=show_window,
            loop=True,
            playback_speed=playback_speed,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, detail=str(exc)) from exc


@app.post("/lanes/4/stop")
def lane4_stop() -> dict[str, Any]:
    return lane4.stop()


@app.get("/lanes/4/frame.jpg")
def lane4_frame() -> Any:
    jpeg = lane4.get_jpeg() or lane4.wait_jpeg(1.5)
    if not jpeg:
        raise HTTPException(404, detail="No frame yet — start Lane 4 stream")
    return StreamingResponse(
        iter([jpeg]),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/lanes/4/stream")
async def lane4_mjpeg() -> StreamingResponse:
    async def gen():
        while True:
            jpeg = await asyncio.to_thread(lane4.wait_jpeg, 2.0)
            if jpeg is None:
                await asyncio.sleep(0.2)
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
            await asyncio.sleep(0.03)

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
    )
