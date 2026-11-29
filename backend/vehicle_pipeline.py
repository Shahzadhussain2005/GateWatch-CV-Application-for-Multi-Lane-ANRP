"""Lane-4 ANPR engine ported from vehicle1.py (7–8 FPS class path).

No plate YOLO — OCR on the lower band of the tracked vehicle bbox.
Playback runs at PLAYBACK_SPEED (2x) so the timeline still feels real.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    CLASS_ALIASES,
    LANE4_VIDEO,
    LANE4_VIDEO_FALLBACK,
    ROOT,
    VEHICLE_WEIGHTS,
)

# Full CPU for ONNX / OpenMP (matches vehicle1.py)
ONNX_CPU_THREADS = max(1, os.cpu_count() or 8)
os.environ.setdefault("OMP_NUM_THREADS", str(ONNX_CPU_THREADS))
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("ORT_NUM_THREADS", str(ONNX_CPU_THREADS))
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

VEHICLE_ONNX = VEHICLE_WEIGHTS.with_suffix(".onnx")
VEHICLE_IMGSZ = 416
USE_ONNX = False  # flip True once onnxruntime + numpy are happy

VEHICLE_HEIGHT = 320
DETECT_EVERY_N = 4
OCR_EVERY_N_FRAMES = 10
OCR_RETRY_FRAMES = 14
OCR_MIN_CONFIDENCE = 0.45
PLATE_CONFIRM_READS = 2
PLATE_BAND_FRAC = 0.32
PLATE_SIDE_MARGIN = 0.18
TRACK_MEMORY_FRAMES = 45
TRACK_RELINK_MAX_GAP = 30
TRACK_RELINK_IOU = 0.25
TRACK_RELINK_CENTER = 0.35
CLASS_WINDOW = 12
CLASS_CHANGE_MIN_VOTES = 6
PLAYBACK_SPEED = 2.0
ENABLE_OCR = True
DISPLAY_WIDTH = 560  # lighter MJPEG encode for dashboard FPS
JPEG_QUALITY = 48
JPEG_EVERY_N = 2  # publish every 2nd shown frame

PLATE_PATTERN = re.compile(
    r"(?:"
    r"[A-Z]{2,4}\d{2,4}"
    r"|\d{2,4}[A-Z]{2,4}"
    r"|[A-Z]{1,3}\d{2,4}[A-Z]{0,3}"
    r")"
)

PassageCallback = Callable[[dict[str, Any]], None]

_vehicle_model: YOLO | None = None
_ocr_reader = None
_ocr_backend: str | None = None
_engine_lock = threading.Lock()


def ensure_onnx_model(weights: Path, onnx_path: Path, imgsz: int, label: str) -> Path:
    if onnx_path.is_file():
        return onnx_path
    if not weights.is_file():
        raise FileNotFoundError(f"{label} weights not found: {weights}")
    exported = YOLO(str(weights), task="detect").export(
        format="onnx",
        imgsz=imgsz,
        batch=1,
        device="cpu",
        simplify=True,
        dynamic=False,
        opset=12,
    )
    exported_path = Path(exported)
    if exported_path.resolve() != onnx_path.resolve():
        onnx_path.write_bytes(exported_path.read_bytes())
    return onnx_path


def load_engine() -> dict[str, Any]:
    """Lazy-load vehicle YOLO (+ OCR) once for the process."""
    global _vehicle_model, _ocr_reader, _ocr_backend
    with _engine_lock:
        if _vehicle_model is not None:
            return {
                "vehicle_loaded": True,
                "ocr_loaded": _ocr_reader is not None,
                "ocr_backend": _ocr_backend,
                "vehicle_path": str(VEHICLE_WEIGHTS),
                "classes": list((_vehicle_model.names or {}).values()),
                "threads": ONNX_CPU_THREADS,
                "playback_speed": PLAYBACK_SPEED,
            }

        weights = VEHICLE_WEIGHTS
        if not weights.is_file():
            raise FileNotFoundError(f"Vehicle weights not found: {weights}")

        model_path: Path = weights
        if USE_ONNX:
            try:
                model_path = ensure_onnx_model(
                    weights, VEHICLE_ONNX, VEHICLE_IMGSZ, "vehicle"
                )
            except Exception as exc:
                print(f"ONNX unavailable ({exc}); using .pt")
                model_path = weights

        print(f"[lane4] Loading vehicle model: {model_path}")
        _vehicle_model = YOLO(str(model_path), task="detect")
        _vehicle_model.predict(
            np.zeros((VEHICLE_IMGSZ, VEHICLE_IMGSZ, 3), dtype=np.uint8),
            imgsz=VEHICLE_IMGSZ,
            device="cpu",
            verbose=False,
        )

        try:
            from paddleocr import PaddleOCR

            _ocr_reader = PaddleOCR(
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,
            )
            _ocr_backend = "paddle"
        except Exception as paddle_exc:
            try:
                from rapidocr_onnxruntime import RapidOCR

                _ocr_reader = RapidOCR()
                _ocr_backend = "rapid"
                print(f"[lane4] RapidOCR (Paddle unavailable: {paddle_exc})")
            except Exception as rapid_exc:
                _ocr_reader = None
                _ocr_backend = None
                print(f"[lane4] OCR disabled ({rapid_exc})")

        return {
            "vehicle_loaded": True,
            "ocr_loaded": _ocr_reader is not None,
            "ocr_backend": _ocr_backend,
            "vehicle_path": str(model_path),
            "classes": list((_vehicle_model.names or {}).values()),
            "threads": ONNX_CPU_THREADS,
            "playback_speed": PLAYBACK_SPEED,
        }


def resize_frame(frame, height=VEHICLE_HEIGHT):
    h, w = frame.shape[:2]
    new_width = max(1, round(w * height / h))
    return cv2.resize(frame, (new_width, height), interpolation=cv2.INTER_AREA)


def vehicle_plate_band(bbox, frame_shape, lower_frac=None, side_margin=None):
    if lower_frac is None:
        lower_frac = PLATE_BAND_FRAC
    if side_margin is None:
        side_margin = PLATE_SIDE_MARGIN
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    band_y1 = y1 + int(h * (1.0 - lower_frac))
    inset = int(w * side_margin)
    bx1, bx2 = x1 + inset, x2 - inset
    fh, fw = frame_shape[:2]
    bx1 = max(0, min(bx1, fw - 1))
    bx2 = max(bx1 + 1, min(bx2, fw))
    by1 = max(0, min(band_y1, fh - 1))
    by2 = max(by1 + 1, min(y2, fh))
    return bx1, by1, bx2, by2


def prepare_ocr_crop(crop, min_height=64, min_width=160, max_scale=1.5, max_side=320):
    if crop is None or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale_down = max_side / longest
        crop = cv2.resize(
            crop,
            (max(1, int(w * scale_down)), max(1, int(h * scale_down))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = crop.shape[:2]
    scale = max(min_height / max(h, 1), min_width / max(w, 1), 1.0)
    scale = min(scale, max_scale)
    if scale > 1.01:
        crop = cv2.resize(
            crop,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
    return crop


def extract_plate_candidate(raw_text: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]", "", str(raw_text).upper())
    if len(cleaned) < 4:
        return ""
    matches = PLATE_PATTERN.findall(cleaned)
    if matches:
        return max(matches, key=len)
    if 4 <= len(cleaned) <= 12 and any(c.isalpha() for c in cleaned) and any(
        c.isdigit() for c in cleaned
    ):
        return cleaned
    return ""


def run_ocr(plate_crop) -> tuple[str, float, str]:
    if _ocr_reader is None or plate_crop is None or plate_crop.size == 0:
        return "", 0.0, ""
    if plate_crop.ndim == 2:
        plate_crop = cv2.cvtColor(plate_crop, cv2.COLOR_GRAY2BGR)
    plate_crop = prepare_ocr_crop(plate_crop)
    lines: list[tuple[str, float, str]] = []
    if _ocr_backend == "paddle":
        results = _ocr_reader.predict(input=plate_crop)
        for result in results:
            data = result.json
            data = data.get("res", data)
            for text, confidence in zip(
                data.get("rec_texts", []), data.get("rec_scores", [])
            ):
                text = str(text).strip()
                if not text:
                    continue
                conf = float(confidence)
                lines.append((extract_plate_candidate(text), conf, text))
    else:
        result, _ = _ocr_reader(plate_crop)
        for item in result or []:
            if len(item) < 3:
                continue
            text = str(item[1]).strip()
            if not text:
                continue
            conf = float(item[2])
            lines.append((extract_plate_candidate(text), conf, text))
    if not lines:
        return "", 0.0, ""
    raw = " | ".join(t for _, _, t in lines)
    plate_lines = [(p, c, t) for p, c, t in lines if p]
    if plate_lines:
        plate, conf, _ = max(plate_lines, key=lambda x: (len(x[0]), x[1]))
        return plate, conf, raw
    joined = extract_plate_candidate("".join(t for _, _, t in lines))
    avg_conf = sum(c for _, c, _ in lines) / len(lines)
    return joined, avg_conf, raw


def byte_track(frame, model):
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=VEHICLE_IMGSZ,
        conf=0.10,
        device="cpu",
        verbose=False,
    )[0]
    vehicles = []
    if results.boxes is None:
        return vehicles
    for box in results.boxes:
        track_id = int(box.id.item()) if box.id is not None else None
        vehicles.append(
            {
                "id": track_id,
                "bbox": tuple(map(int, box.xyxy[0].tolist())),
                "car_type": results.names[int(box.cls.item())],
                "confidence": float(box.conf.item()),
            }
        )
    return vehicles


def draw_label(image, text, origin, color, font_scale=0.55, thickness=2):
    font = cv2.FONT_HERSHEY_DUPLEX
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    padding = 6
    x = max(0, min(origin[0], image.shape[1] - text_width - padding * 2))
    y = max(text_height + padding, min(origin[1], image.shape[0] - padding))
    top = y - text_height - padding
    bottom = min(image.shape[0] - 1, y + baseline + padding)
    right = min(image.shape[1] - 1, x + text_width + padding * 2)
    cv2.rectangle(image, (x, top), (right, bottom), (24, 28, 34), cv2.FILLED)
    cv2.rectangle(image, (x, top), (right, bottom), color, 1, cv2.LINE_AA)
    cv2.putText(
        image,
        text,
        (x + padding, y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def overlap_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(1, area_a + area_b - intersection)


def center_close(a, b, max_frac=TRACK_RELINK_CENTER):
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    aw, ah = max(1, a[2] - a[0]), max(1, a[3] - a[1])
    bw, bh = max(1, b[2] - b[0]), max(1, b[3] - b[1])
    scale = max(aw, ah, bw, bh)
    dist = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
    return dist <= max_frac * scale


def pick_primary_vehicle(lane_vehicles, preferred_id=None):
    if not lane_vehicles:
        return None
    if preferred_id is not None:
        for v in lane_vehicles:
            if v["stable_id"] == preferred_id:
                return v

    def score(v):
        x1, y1, x2, y2 = v["bbox"]
        return (y2, (x2 - x1) * (y2 - y1))

    return max(lane_vehicles, key=score)


class StableVehicleStore:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, detections, frame_index):
        candidates = []
        for det in detections:
            tid = det["id"]
            bbox = det["bbox"]
            best_id, best_score = None, -1.0
            for stable_id, state in self.tracks.items():
                if frame_index - state["seen"] > TRACK_RELINK_MAX_GAP:
                    continue
                if state["seen"] == frame_index:
                    continue
                iou = overlap_iou(bbox, state["bbox"])
                same_raw_id = tid is not None and tid == state["raw_id"]
                near = center_close(bbox, state["bbox"])
                if same_raw_id or iou >= TRACK_RELINK_IOU or (near and iou >= 0.08):
                    score = iou + (2.0 if same_raw_id else 0.0) + (0.3 if near else 0.0)
                    if score > best_score:
                        best_score, best_id = score, stable_id
            candidates.append((best_score, best_id, det))

        candidates.sort(key=lambda x: x[0], reverse=True)
        used = set()
        output = []
        for _, matched, det in candidates:
            if matched is not None and (
                matched in used or self.tracks[matched]["seen"] == frame_index
            ):
                matched = None
            if matched is None:
                matched = self.next_id
                self.next_id += 1
                self.tracks[matched] = {
                    "seen": -1,
                    "raw_id": None,
                    "bbox": det["bbox"],
                    "history": deque(maxlen=CLASS_WINDOW),
                    "class_name": None,
                    "plate_votes": Counter(),
                    "plate": "",
                    "last_ocr": -OCR_RETRY_FRAMES,
                    "emitted": False,
                }
            used.add(matched)
            st = self.tracks[matched]
            st["seen"] = frame_index
            st["raw_id"] = det["id"]
            st["bbox"] = det["bbox"]
            st["history"].append((det["car_type"], max(0.01, det["confidence"])))
            score_by_class = Counter()
            count_by_class = Counter()
            for cls, conf in st["history"]:
                score_by_class[cls] += conf
                count_by_class[cls] += 1
            candidate = score_by_class.most_common(1)[0][0]
            current = st["class_name"]
            if current is None:
                st["class_name"] = candidate
            elif candidate != current:
                if (
                    count_by_class[candidate] >= CLASS_CHANGE_MIN_VOTES
                    and score_by_class[candidate] > 1.6 * score_by_class[current]
                ):
                    st["class_name"] = candidate
            output.append(
                {
                    "stable_id": matched,
                    "bbox": det["bbox"],
                    "car_type": st["class_name"],
                    "confidence": det["confidence"],
                }
            )

        for stable_id, st in list(self.tracks.items()):
            if frame_index - st["seen"] > TRACK_MEMORY_FRAMES:
                del self.tracks[stable_id]
        return output

    def read_plate(self, stable_id, text, confidence, frame_index):
        st = self.tracks.get(stable_id)
        if st is None:
            return False
        st["last_ocr"] = frame_index
        text = extract_plate_candidate(text) if text else ""
        text = re.sub(r"[^A-Z0-9]", "", text.upper())
        if len(text) < 4 or confidence < OCR_MIN_CONFIDENCE:
            return False
        if st["plate"]:
            return False
        st["plate_votes"][text] += 1
        if st["plate_votes"][text] >= PLATE_CONFIRM_READS:
            st["plate"] = text
            print(f"[lane4] Confirmed plate: ID {stable_id} = {text}")
            return True
        return False

    def plate_label(self, stable_id):
        st = self.tracks.get(stable_id)
        if not st:
            return "Pending"
        if st["plate"]:
            return st["plate"]
        if st["plate_votes"]:
            return "Verifying..."
        return "Pending"


def resolve_lane4_video() -> Path:
    if LANE4_VIDEO.is_file():
        return LANE4_VIDEO
    if LANE4_VIDEO_FALLBACK.is_file():
        return LANE4_VIDEO_FALLBACK
    alt = ROOT / "Entry Lane 4_2026-11-07-163000_2026-11-07-163219.dav"
    if alt.is_file():
        return alt
    raise FileNotFoundError("Lane 4 video not found")


def build_lane_polygon(width: int, height: int) -> np.ndarray:
    lane_points = [
        (740, 844),
        (1480, 825),
        (2100, 1100),
        (2550, 1550),
        (2580, 1910),
        (1700, 1880),
        (1080, 1880),
    ]
    return np.array(
        [[int(x * width / 2592), int(y * height / 1944)] for x, y in lane_points],
        dtype=np.int32,
    )


@dataclass
class LaneStreamState:
    running: bool = False
    lane: int = 4
    video_path: str | None = None
    frame_index: int = 0
    processed: int = 0
    fps: float = 0.0
    display_fps: float = 0.0
    play_fps: float = 0.0
    playback_speed: float = PLAYBACK_SPEED
    last_vehicle: str | None = None
    last_plate: str | None = None
    last_error: str | None = None
    started_at: str | None = None
    detections: int = 0
    skipped: int = 0
    backend: str = "vehicle1"
    recent: list[dict[str, Any]] = field(default_factory=list)


class Lane4Vehicle1Stream:
    """Dashboard + OpenCV window runner using the vehicle1.py algorithm."""

    def __init__(self) -> None:
        self.state = LaneStreamState()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._jpeg_lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._jpeg_cond = threading.Condition(self._jpeg_lock)
        self._on_passage: PassageCallback | None = None

    def status(self) -> dict[str, Any]:
        return {
            "running": self.state.running,
            "lane": self.state.lane,
            "videoPath": self.state.video_path,
            "frameIndex": self.state.frame_index,
            "processed": self.state.processed,
            "fps": round(self.state.display_fps or self.state.fps, 2),
            "displayFps": round(self.state.display_fps, 2),
            "playFps": round(self.state.play_fps, 2),
            "playbackSpeed": self.state.playback_speed,
            "lastVehicle": self.state.last_vehicle,
            "lastPlate": self.state.last_plate,
            "detections": self.state.detections,
            "skipped": self.state.skipped,
            "startedAt": self.state.started_at,
            "error": self.state.last_error,
            "recent": self.state.recent[:12],
            "hasFrame": self._jpeg is not None,
            "backend": self.state.backend,
            "cpuThreads": ONNX_CPU_THREADS,
        }

    def get_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._jpeg

    def wait_jpeg(self, timeout: float = 2.0) -> bytes | None:
        """Block until a *new* JPEG is published (avoids MJPEG busy-spin)."""
        with self._jpeg_cond:
            prev = self._jpeg
            self._jpeg_cond.wait(timeout=timeout)
            return self._jpeg if self._jpeg is not None else prev

    def _publish_jpeg(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if not ok:
            return
        data = buf.tobytes()
        with self._jpeg_cond:
            self._jpeg = data
            self._jpeg_cond.notify_all()

    def start(
        self,
        *,
        on_passage: PassageCallback | None = None,
        show_window: bool = False,
        loop: bool = True,
        playback_speed: float = PLAYBACK_SPEED,
        **_ignored,
    ) -> dict[str, Any]:
        if self.state.running:
            return self.status()
        info = load_engine()
        video = resolve_lane4_video()
        self._on_passage = on_passage
        self._stop.clear()
        self.state = LaneStreamState(
            running=True,
            lane=4,
            video_path=str(video),
            started_at=datetime.now(timezone.utc).isoformat(),
            playback_speed=float(playback_speed),
            backend=f"vehicle1/{info.get('ocr_backend') or 'no-ocr'}",
        )
        self._thread = threading.Thread(
            target=self._run,
            kwargs={
                "video": video,
                "show_window": show_window,
                "loop": loop,
                "playback_speed": float(playback_speed),
            },
            name="lane4-vehicle1",
            daemon=True,
        )
        self._thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)
        self.state.running = False
        try:
            cv2.destroyWindow("GateWatch · Lane 4")
        except Exception:
            pass
        return self.status()

    def _emit_passage(self, vehicle_class: str, plate: str, confidence: float) -> None:
        mapped = CLASS_ALIASES.get(
            (vehicle_class or "").strip().lower(), vehicle_class or "Sedan"
        )
        self.state.detections += 1
        self.state.last_vehicle = mapped
        self.state.last_plate = plate
        event = {
            "lane": 4,
            "vehicleClass": mapped,
            "plate": plate,
            "confidence": confidence,
            "enteredAt": datetime.now(timezone.utc).isoformat(),
            "source": "vehicle1-lane4",
        }
        self.state.recent.insert(0, event)
        self.state.recent = self.state.recent[:40]
        if self._on_passage:
            self._on_passage(event)

    def _run(
        self,
        *,
        video: Path,
        show_window: bool,
        loop: bool,
        playback_speed: float,
    ) -> None:
        assert _vehicle_model is not None
        window = "GateWatch · Lane 4"
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            self.state.last_error = f"Cannot open video: {video}"
            self.state.running = False
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        if fps < 1 or fps > 240:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        lane_polygon = build_lane_polygon(width, height)
        save_width = max(2, int(DISPLAY_WIDTH) // 2 * 2)
        save_height = max(2, round(height * save_width / width) // 2 * 2)
        play_fps = max(1.0, fps * float(playback_speed))
        self.state.play_fps = play_fps

        if show_window:
            try:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window, save_width, save_height)
            except Exception as exc:
                show_window = False
                self.state.last_error = f"OpenCV window unavailable: {exc}"

        store = StableVehicleStore()
        primary_id = None
        primary = None
        lane_vehicles: list[dict] = []
        processed = 0
        detect_ticks = 0
        source_frame = 0
        skipped = 0
        start = time.perf_counter()
        last_show_t = start
        display_fps = 0.0

        ocr_lock = threading.Lock()
        ocr_busy = False
        ocr_pending = None

        def ocr_worker():
            nonlocal ocr_busy, ocr_pending
            while True:
                with ocr_lock:
                    job = ocr_pending
                    ocr_pending = None
                    if job is None:
                        ocr_busy = False
                        return
                    ocr_busy = True
                owner, crop, frame_index = job
                try:
                    plate_text, confidence, _raw = run_ocr(crop)
                    confirmed = store.read_plate(
                        owner, plate_text, confidence, frame_index
                    )
                    if confirmed:
                        st = store.tracks.get(owner)
                        if st and not st.get("emitted"):
                            st["emitted"] = True
                            self._emit_passage(
                                st.get("class_name") or "Sedan",
                                st["plate"],
                                float(confidence),
                            )
                except Exception as exc:
                    print(f"[lane4] OCR failed ID {owner}: {exc}")
                    if owner in store.tracks:
                        store.tracks[owner]["last_ocr"] = frame_index
                with ocr_lock:
                    if ocr_pending is None:
                        ocr_busy = False
                        return

        print(
            f"[lane4] vehicle1 pipeline | playback {playback_speed:g}x "
            f"(~{play_fps:.1f} FPS target) | detect every {DETECT_EVERY_N}"
        )

        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        source_frame = 0
                        continue
                    break
                source_frame += 1
                processed += 1
                self.state.processed = processed
                self.state.frame_index = source_frame

                # 2x timeline: drop source frames (same as vehicle1 PLAYBACK_SPEED)
                drop_n = max(0, int(round(float(playback_speed))) - 1)
                for _ in range(drop_n):
                    if not cap.grab():
                        break
                    source_frame += 1
                    skipped += 1
                self.state.skipped = skipped

                if detect_ticks % max(DETECT_EVERY_N, 1) == 0:
                    small = resize_frame(frame, VEHICLE_HEIGHT)
                    detections = byte_track(small, _vehicle_model)
                    sx, sy = width / small.shape[1], height / small.shape[0]
                    full = []
                    for det in detections:
                        x1, y1, x2, y2 = det["bbox"]
                        full.append(
                            {
                                **det,
                                "bbox": (
                                    max(0, round(x1 * sx)),
                                    max(0, round(y1 * sy)),
                                    min(width, round(x2 * sx)),
                                    min(height, round(y2 * sy)),
                                ),
                            }
                        )
                    stable = store.update(full, processed)
                    lane_vehicles = []
                    for v in stable:
                        x1, y1, x2, y2 = v["bbox"]
                        center = ((x1 + x2) / 2, (y1 + y2) / 2)
                        if cv2.pointPolygonTest(lane_polygon, center, False) >= 0:
                            lane_vehicles.append(v)
                    primary = pick_primary_vehicle(
                        lane_vehicles, preferred_id=primary_id
                    )
                    primary_id = (
                        primary["stable_id"] if primary is not None else None
                    )
                    if primary is not None:
                        self.state.last_vehicle = primary.get("car_type")
                        label = store.plate_label(primary["stable_id"])
                        if label not in ("Pending", "Verifying..."):
                            self.state.last_plate = label
                detect_ticks += 1

                if (
                    ENABLE_OCR
                    and _ocr_reader is not None
                    and primary is not None
                    and (detect_ticks == 1 or detect_ticks % OCR_EVERY_N_FRAMES == 0)
                ):
                    track = store.tracks[primary["stable_id"]]
                    if (
                        not track["plate"]
                        and processed - track["last_ocr"] >= OCR_RETRY_FRAMES
                    ):
                        owner = primary["stable_id"]
                        bx1, by1, bx2, by2 = vehicle_plate_band(
                            primary["bbox"], frame.shape
                        )
                        crop = frame[by1:by2, bx1:bx2].copy()
                        track["last_ocr"] = processed
                        with ocr_lock:
                            ocr_pending = (owner, crop, processed)
                            should_start = not ocr_busy
                            if should_start:
                                ocr_busy = True
                        if should_start:
                            threading.Thread(target=ocr_worker, daemon=True).start()

                preview = cv2.resize(
                    frame, (save_width, save_height), interpolation=cv2.INTER_AREA
                )
                sx_p, sy_p = save_width / width, save_height / height
                focus = [primary] if primary is not None else []
                for v in focus:
                    x1, y1, x2, y2 = v["bbox"]
                    px1, py1 = int(x1 * sx_p), int(y1 * sy_p)
                    px2, py2 = int(x2 * sx_p), int(y2 * sy_p)
                    sid = v["stable_id"]
                    cv2.rectangle(
                        preview, (px1, py1), (px2, py2), (0, 210, 255), 2
                    )
                    label = (
                        f"ID:{sid} | {v['car_type']} | {store.plate_label(sid)}"
                    )
                    draw_label(
                        preview,
                        label,
                        (px1, max(40, py1 - 12)),
                        (0, 210, 255),
                    )

                poly_prev = np.array(
                    [[int(x * sx_p), int(y * sy_p)] for x, y in lane_polygon],
                    dtype=np.int32,
                )
                cv2.polylines(preview, [poly_prev], True, (255, 150, 40), 2)

                now = time.perf_counter()
                dt = now - last_show_t
                if dt > 0:
                    instant = 1.0 / dt
                    display_fps = (
                        0.85 * display_fps + 0.15 * instant
                        if display_fps
                        else instant
                    )
                last_show_t = now
                self.state.display_fps = display_fps
                self.state.fps = display_fps

                hud = (
                    f"Display {display_fps:.1f} FPS | Target {play_fps:.1f} "
                    f"({playback_speed:g}x) | Frame {source_frame} | "
                    f"Skipped {skipped}"
                )
                draw_label(preview, hud, (12, 36), (0, 255, 255))
                if JPEG_EVERY_N <= 1 or processed % JPEG_EVERY_N == 0:
                    self._publish_jpeg(preview)

                if show_window:
                    cv2.imshow(window, preview)
                    # Don't pad waitKey to play_fps — that stacks on inference time
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                # Headless: never sleep when behind; let the CPU run at max infer FPS
        except Exception as exc:
            self.state.last_error = str(exc)
            print(f"[lane4] error: {exc}")
        finally:
            cap.release()
            self.state.running = False
            if show_window:
                try:
                    cv2.destroyWindow(window)
                except Exception:
                    pass


lane4 = Lane4Vehicle1Stream()
