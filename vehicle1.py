"""Windows DAV ANPR: ONNX vehicle detect + OCR on vehicle lower band (no plate YOLO).
Install: pip install ultralytics onnx onnxruntime opencv-python paddleocr paddlepaddle
Press Q to exit. Annotated MP4 is saved separately; original DAV is untouched.
"""
import os
import time
import re
import threading
from collections import Counter, deque
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# Use every logical CPU thread for ONNX Runtime (i7-8565U => 8).
ONNX_CPU_THREADS = max(1, os.cpu_count() or 8)
os.environ["OMP_NUM_THREADS"] = str(ONNX_CPU_THREADS)
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["ORT_NUM_THREADS"] = str(ONNX_CPU_THREADS)

# Models are created ONCE, never inside the frame loop.
ROOT = Path(__file__).resolve().parent
VEHICLE_WEIGHTS = ROOT / "models" / "best.pt"
if not VEHICLE_WEIGHTS.is_file():
    VEHICLE_WEIGHTS = ROOT / "best.pt"
VEHICLE_ONNX = VEHICLE_WEIGHTS.with_suffix(".onnx")
VEHICLE_IMGSZ = 416
# Plate YOLO unused: OCR runs on the lower band of each vehicle bbox instead.
# PLATE_WEIGHTS = Path("number-plate-yolo26s.pt")
# PLATE_ONNX = PLATE_WEIGHTS.with_suffix(".onnx")
# PLATE_IMGSZ = 640


def ensure_onnx_model(weights, onnx_path, imgsz, label):
    """Reuse an existing ONNX export, or create it once."""
    weights = Path(weights)
    onnx_path = Path(onnx_path)
    if onnx_path.is_file():
        print(f"Reusing ONNX {label} model: {onnx_path}")
        return onnx_path
    if not weights.is_file():
        raise FileNotFoundError(f"{label} weights not found: {weights.resolve()}")
    print(f"Exporting {label} to ONNX (first run only)...")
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
        # Ultralytics writes next to the .pt; keep a stable path beside the weights.
        onnx_path.write_bytes(exported_path.read_bytes())
    if not onnx_path.is_file():
        raise RuntimeError(f"Invalid ONNX export for {label}: {exported_path}")
    return onnx_path


def report_onnx_session(model, label):
    """Print ONNX Runtime provider/thread info after Ultralytics binds the backend."""
    try:
        predictor = getattr(model, "predictor", None)
        backend = getattr(predictor, "model", None) if predictor is not None else None
        session = getattr(backend, "session", None)
        if session is None:
            print(f"ONNX {label}: session not ready for report")
            return
        providers = session.get_providers()
        print(f"ONNX {label}: providers={providers}, threads={ONNX_CPU_THREADS}")
    except Exception as exc:
        print(f"ONNX {label}: could not read session properties ({exc})")


USE_ONNX = False  # Set True after onnxruntime + compatible numpy are installed


def load_vehicle_model():
    """Load .pt by default; optional ONNX for CPU speed."""
    weights = Path(VEHICLE_WEIGHTS)
    if not weights.is_file():
        raise FileNotFoundError(f"Vehicle weights not found: {weights.resolve()}")

    model_path = weights
    if USE_ONNX:
        try:
            model_path = ensure_onnx_model(
                VEHICLE_WEIGHTS, VEHICLE_ONNX, VEHICLE_IMGSZ, "vehicle"
            )
        except Exception as exc:
            print(f"ONNX unavailable ({exc}); using PyTorch weights: {weights}")
            model_path = weights

    print(f"Loading vehicle model: {model_path}")
    model = YOLO(str(model_path), task="detect")
    model.predict(
        np.zeros((VEHICLE_IMGSZ, VEHICLE_IMGSZ, 3), dtype=np.uint8),
        imgsz=VEHICLE_IMGSZ,
        device="cpu",
        verbose=False,
    )
    if Path(model_path).suffix.lower() == ".onnx":
        report_onnx_session(model, "vehicle")
    print("Vehicle classes:", model.names)
    return model


vehicle_model = load_vehicle_model()


def load_ocr_reader():
    """Prefer PaddleOCR; fall back to RapidOCR when Paddle is unavailable."""
    try:
        from paddleocr import PaddleOCR

        common = dict(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            # oneDNN/MkLDNN crashes this PaddleOCR build on Windows CPU.
            enable_mkldnn=False,
        )
        # Lightest first: v6 tiny → v5 mobile → default medium.
        candidates = [
            ("PP-OCRv6_tiny", {
                "text_detection_model_name": "PP-OCRv6_tiny_det",
                "text_recognition_model_name": "PP-OCRv6_tiny_rec",
            }),
            ("PP-OCRv5_mobile", {
                "text_detection_model_name": "PP-OCRv5_mobile_det",
                "text_recognition_model_name": "PP-OCRv5_mobile_rec",
            }),
            ("default", {}),
        ]
        last_error = None
        for label, model_kwargs in candidates:
            try:
                print(f"Loading OCR backend: {label}")
                reader = PaddleOCR(**common, **model_kwargs)
                print(f"OCR ready: {label}")
                return reader, "paddle"
            except Exception as exc:
                last_error = exc
                print(f"OCR backend {label} unavailable ({exc})")
        raise RuntimeError(f"Could not initialize PaddleOCR: {last_error}")
    except Exception as paddle_exc:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as rapid_exc:
            raise RuntimeError(
                f"PaddleOCR unavailable ({paddle_exc}); "
                f"RapidOCR also missing ({rapid_exc}). "
                "Install: pip install rapidocr-onnxruntime onnxruntime"
            ) from rapid_exc
        print(f"OCR ready: RapidOCR (PaddleOCR unavailable: {paddle_exc})")
        return RapidOCR(), "rapid"


ocr_reader, OCR_BACKEND = load_ocr_reader()


def resize_frame(frame, height=480):
    h, w = frame.shape[:2]
    new_width = max(1, round(w * height / h))
    return cv2.resize(frame, (new_width, height), interpolation=cv2.INTER_AREA)


def yolo_cartype(frame):
    return vehicle_model.predict(
        frame, imgsz=VEHICLE_IMGSZ, conf=0.25, device="cpu", verbose=False
    )[0]


def vehicle_plate_band(bbox, frame_shape, lower_frac=None, side_margin=None):
    """Return (x1, y1, x2, y2) for a tight front/lower plate band."""
    if lower_frac is None:
        lower_frac = PLATE_BAND_FRAC
    if side_margin is None:
        side_margin = PLATE_SIDE_MARGIN
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    # Focus on lower band and inset sides (skip mirrors / background).
    band_y1 = y1 + int(h * (1.0 - lower_frac))
    inset = int(w * side_margin)
    bx1, bx2 = x1 + inset, x2 - inset
    fh, fw = frame_shape[:2]
    bx1 = max(0, min(bx1, fw - 1))
    bx2 = max(bx1 + 1, min(bx2, fw))
    by1 = max(0, min(band_y1, fh - 1))
    by2 = max(by1 + 1, min(y2, fh))
    return bx1, by1, bx2, by2


def prepare_ocr_crop(
    crop,
    min_height=64,
    min_width=160,
    max_scale=1.5,
    max_side=320,
):
    """Mild upscale for tiny bands; downscale large crops to keep OCR fast."""
    if crop is None or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    # Cap large vehicle-band crops — these dominate OCR time.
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


# Plate-like tokens: letters then digits, or digits then letters (common local formats).
PLATE_PATTERN = re.compile(
    r"(?:"
    r"[A-Z]{2,4}\d{2,4}"           # e.g. ALR369, ABCD12
    r"|\d{2,4}[A-Z]{2,4}"          # e.g. 1234AB
    r"|[A-Z]{1,3}\d{2,4}[A-Z]{0,3}"  # e.g. A1234, AB12CD
    r")"
)


def extract_plate_candidate(raw_text):
    """Normalize OCR text and keep the best plate-like token."""
    cleaned = re.sub(r"[^A-Z0-9]", "", str(raw_text).upper())
    if len(cleaned) < 4:
        return ""
    matches = PLATE_PATTERN.findall(cleaned)
    if matches:
        # Prefer the longest match (usually the full plate).
        return max(matches, key=len)
    # Fallback: whole cleaned string if it looks plate-sized.
    if 4 <= len(cleaned) <= 12 and any(c.isalpha() for c in cleaned) and any(
        c.isdigit() for c in cleaned
    ):
        return cleaned
    return ""


def OCR(plate_crop):
    """Return (plate_text, confidence, raw_ocr_text)."""
    if plate_crop is None or plate_crop.size == 0:
        return "", 0.0, ""
    if plate_crop.ndim == 2:
        plate_crop = cv2.cvtColor(plate_crop, cv2.COLOR_GRAY2BGR)
    plate_crop = prepare_ocr_crop(plate_crop)

    lines = []  # (plate_candidate_or_empty, conf, raw_text)
    if OCR_BACKEND == "paddle":
        results = ocr_reader.predict(input=plate_crop)
        for result in results:
            data = result.json
            data = data.get("res", data)
            for text, confidence in zip(data.get("rec_texts", []), data.get("rec_scores", [])):
                text = str(text).strip()
                if not text:
                    continue
                conf = float(confidence)
                candidate = extract_plate_candidate(text)
                lines.append((candidate, conf, text))
    else:
        # RapidOCR returns (result_list, elapsed); each item is [box, text, score].
        result, _ = ocr_reader(plate_crop)
        for item in result or []:
            if len(item) < 3:
                continue
            text = str(item[1]).strip()
            if not text:
                continue
            conf = float(item[2])
            candidate = extract_plate_candidate(text)
            lines.append((candidate, conf, text))

    if not lines:
        return "", 0.0, ""

    raw = " | ".join(t for _, _, t in lines)
    # Prefer lines that already look like plates; else try joined text.
    plate_lines = [(p, c, t) for p, c, t in lines if p]
    if plate_lines:
        plate, conf, _ = max(plate_lines, key=lambda x: (len(x[0]), x[1]))
        return plate, conf, raw

    joined = extract_plate_candidate("".join(t for _, _, t in lines))
    avg_conf = sum(c for _, c, _ in lines) / len(lines)
    return joined, avg_conf, raw


def byte_track(frame, model):
    """Vehicle detection + tracking on the reduced frame."""
    results = model.track(
        frame, persist=True, tracker="bytetrack.yaml", imgsz=VEHICLE_IMGSZ,
        conf=0.10, device="cpu", verbose=False,
    )[0]
    vehicles = []
    if results.boxes is None:
        return vehicles

    # A valid detection may not yet have a ByteTrack ID. Still show
    # its vehicle class; otherwise a visible car can disappear entirely.
    for box in results.boxes:
        track_id = int(box.id.item()) if box.id is not None else None
        vehicles.append({
            "id": track_id,
            "bbox": tuple(map(int, box.xyxy[0].tolist())),
            "car_type": results.names[int(box.cls.item())],
            "confidence": float(box.conf.item()),
        })
    return vehicles


def draw_label(image, text, origin, color, font_scale=0.7, thickness=2):
    """Draw readable, color-accented text for the display overlay."""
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
    cv2.putText(image, text, (x + padding, y), font, font_scale,
                (255, 255, 255), thickness, cv2.LINE_AA)



# =====================================
# Stability and performance controls
# =====================================
VEHICLE_HEIGHT = 360          # Lower = faster track on CPU
DETECT_EVERY_N = 3            # Run YOLO/ByteTrack every N shown frames; hold boxes between
OCR_EVERY_N_FRAMES = 8        # OCR vehicle lower-band every N detect frames
OCR_RETRY_FRAMES = 12         # Avoid hammering OCR on failed reads
OCR_MIN_CONFIDENCE = 0.45     # Crop OCR is noisier than a tight plate crop
PLATE_CONFIRM_READS = 2       # Require 2 matching readings to lock text
PLATE_BAND_FRAC = 0.32        # Lower ~32% of vehicle bbox for OCR
PLATE_SIDE_MARGIN = 0.18      # Stronger side inset to shrink crop width
OCR_DEBUG = False             # Print raw OCR results while tuning
SHOW_OCR_BAND = False         # Extra green crop box; keep off for single-box display
TRACK_MEMORY_FRAMES = 45      # Keep a lost car longer before dropping its ID
TRACK_RELINK_MAX_GAP = 30     # Reconnect after longer gaps (slow CPU = big motion)
TRACK_RELINK_IOU = 0.25       # Lower IoU: cars grow fast as they approach the camera
TRACK_RELINK_CENTER = 0.35    # Also match by center distance vs box size
CLASS_WINDOW = 12            # Use up to 12 recent classifications
CLASS_CHANGE_MIN_VOTES = 6   # Switching an established class needs sustained evidence
REALTIME_SKIP_FRAMES = False  # False: process every shown frame (no wall-clock skip)
PLAYBACK_SPEED = 2.0         # 2.0 = ~2x timeline (skip frames + shorter waitKey)
SAVE_VIDEO = True            # Save annotated frames to MP4 (shown frames only when realtime)
OUTPUT_FOLDER_NAME = "anpr_outputs"  # Inside the source video parent folder
ENABLE_OCR = True             # Set False for max preview smoothness (detect-only)


def overlap_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return intersection / max(1, area_a + area_b - intersection)


def center_close(a, b, max_frac=TRACK_RELINK_CENTER):
    """True when box centers are close relative to the larger box size."""
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    aw, ah = max(1, a[2] - a[0]), max(1, a[3] - a[1])
    bw, bh = max(1, b[2] - b[0]), max(1, b[3] - b[1])
    scale = max(aw, ah, bw, bh)
    dist = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
    return dist <= max_frac * scale


def pick_primary_vehicle(lane_vehicles, preferred_id=None):
    """Keep a single on-screen vehicle: sticky ID, else closest/largest in ROI."""
    if not lane_vehicles:
        return None
    if preferred_id is not None:
        for v in lane_vehicles:
            if v['stable_id'] == preferred_id:
                return v
    # Entry-lane: lowest bottom edge ≈ nearest camera; break ties by area.
    def score(v):
        x1, y1, x2, y2 = v['bbox']
        return (y2, (x2 - x1) * (y2 - y1))
    return max(lane_vehicles, key=score)


class StableVehicleStore:
    """Application-level stable IDs; ByteTrack IDs may disappear or change."""
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, detections, frame_index):
        candidates = []
        for det in detections:
            tid = det['id']
            bbox = det['bbox']
            best_id, best_score = None, -1.0
            for stable_id, state in self.tracks.items():
                if frame_index - state['seen'] > TRACK_RELINK_MAX_GAP:
                    continue
                # Never let one historical track claim two detections in one frame.
                if state['seen'] == frame_index:
                    continue
                iou = overlap_iou(bbox, state['bbox'])
                same_raw_id = tid is not None and tid == state['raw_id']
                near = center_close(bbox, state['bbox'])
                # Same ByteTrack ID, strong IoU, or same car that just grew/moved.
                if same_raw_id or iou >= TRACK_RELINK_IOU or (near and iou >= 0.08):
                    score = iou + (2.0 if same_raw_id else 0.0) + (0.3 if near else 0.0)
                    if score > best_score:
                        best_score, best_id = score, stable_id
            candidates.append((best_score, best_id, det))

        # Match high-quality detections first so two objects never take one stable ID.
        candidates.sort(key=lambda x: x[0], reverse=True)
        used = set()
        output = []
        for _, matched, det in candidates:
            if matched is not None and (
                matched in used or self.tracks[matched]['seen'] == frame_index
            ):
                matched = None
            if matched is None:
                matched = self.next_id
                self.next_id += 1
                self.tracks[matched] = {
                    'seen': -1, 'raw_id': None, 'bbox': det['bbox'],
                    'history': deque(maxlen=CLASS_WINDOW),
                    'class_name': None, 'plate_votes': Counter(),
                    'plate': '', 'last_ocr': -OCR_RETRY_FRAMES,
                }
            used.add(matched)
            st = self.tracks[matched]
            st['seen'] = frame_index
            st['raw_id'] = det['id']
            st['bbox'] = det['bbox']
            st['history'].append((det['car_type'], max(0.01, det['confidence'])))
            score_by_class = Counter()
            count_by_class = Counter()
            for cls, conf in st['history']:
                score_by_class[cls] += conf
                count_by_class[cls] += 1
            candidate = score_by_class.most_common(1)[0][0]
            current = st['class_name']
            if current is None:
                # First observation gives a provisional label, then voting stabilizes it.
                st['class_name'] = candidate
            elif candidate != current:
                # Hysteresis: a one-frame SUV/Sedan prediction cannot flip the label.
                if (count_by_class[candidate] >= CLASS_CHANGE_MIN_VOTES and
                    score_by_class[candidate] > 1.6 * score_by_class[current]):
                    st['class_name'] = candidate
            output.append({'stable_id': matched, 'bbox': det['bbox'],
                           'car_type': st['class_name'], 'confidence': det['confidence']})

        for stable_id, st in list(self.tracks.items()):
            if frame_index - st['seen'] > TRACK_MEMORY_FRAMES:
                del self.tracks[stable_id]
        return output

    def read_plate(self, stable_id, text, confidence, frame_index):
        st = self.tracks.get(stable_id)
        if st is None:
            return
        st['last_ocr'] = frame_index
        text = extract_plate_candidate(text) if text else ""
        text = re.sub(r'[^A-Z0-9]', '', text.upper())
        if len(text) < 4 or confidence < OCR_MIN_CONFIDENCE:
            return
        # Do not overwrite confirmed plate with a one-off conflicting OCR result.
        if st['plate']:
            return
        st['plate_votes'][text] += 1
        if st['plate_votes'][text] >= PLATE_CONFIRM_READS:
            st['plate'] = text
            print(f"Confirmed plate: ID {stable_id} = {text}")

    def plate_label(self, stable_id):
        st = self.tracks.get(stable_id)
        if not st:
            return 'Pending'
        if st['plate']:
            return st['plate']
        if st['plate_votes']:
            return 'Verifying...'
        return 'Pending'


def main(video_path, display_width=960):
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f'Video not found: {video_path}')
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot decode DAV: {video_path}')

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if fps < 1 or fps > 240:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 1 or height < 1:
        raise RuntimeError('Video resolution is invalid')

    # Original ROI from the supplied script (reference footage: 2592x1944).
    lane_points = [(740, 844), (1480, 825), (2100, 1100),
                   (2550, 1550), (2580, 1910), (1700, 1880), (1080, 1880)]
    lane_polygon = np.array([[int(x * width/2592), int(y * height/1944)]
                             for x, y in lane_points], dtype=np.int32)
    rx, ry, rw, rh = cv2.boundingRect(lane_polygon)
    rx2, ry2 = min(width, rx+rw), min(height, ry+rh)

    window = 'Vehicle ANPR - Crop OCR (Q to quit)'
    # Ensure even dimensions for good MP4 player compatibility.
    save_width = max(2, int(display_width) // 2 * 2)
    save_height = max(2, round(height * save_width / width) // 2 * 2)
    writer = None
    output_path = None
    if SAVE_VIDEO:
        output_dir = video_path.parent / OUTPUT_FOLDER_NAME
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_realtime" if REALTIME_SKIP_FRAMES else "_annotated"
        output_path = output_dir / f'{video_path.stem}{suffix}.mp4'
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps,
            (save_width, save_height)
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f'Cannot create MP4 recording: {output_path}')
        mode = "realtime shown frames" if REALTIME_SKIP_FRAMES else "all source frames"
        print(f'Saving annotated video ({mode}) to: {output_path}')
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, save_width, save_height)
    except Exception:
        if writer is not None:
            writer.release()
        cap.release()
        raise
    store = StableVehicleStore()
    primary_id = None
    primary = None
    lane_vehicles = []
    processed = 0
    detect_ticks = 0
    source_frame = 0
    skipped = 0
    start = time.perf_counter()
    last_show_t = start
    display_fps = 0.0

    ocr_lock = threading.Lock()
    ocr_busy = False
    ocr_pending = None  # (stable_id, crop, frame_index)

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
                plate_text, confidence, raw_text = OCR(crop)
                if OCR_DEBUG:
                    print(
                        f"OCR ID {owner}: raw='{raw_text}' "
                        f"plate='{plate_text}' conf={confidence:.2f}"
                    )
                store.read_plate(owner, plate_text, confidence, frame_index)
            except Exception as exc:
                print(f"OCR failed for ID {owner}: {exc}")
                if owner in store.tracks:
                    store.tracks[owner]['last_ocr'] = frame_index
            with ocr_lock:
                if ocr_pending is None:
                    ocr_busy = False
                    return
            # Another job arrived; loop without exiting.

    print('Vehicle classes:', vehicle_model.names)
    print(
        f'OCR={"on" if ENABLE_OCR else "off"} | backend={OCR_BACKEND} | '
        f'detect every {DETECT_EVERY_N} | band={int(PLATE_BAND_FRAC*100)}%'
    )
    print('Display: single primary vehicle box; boxes held between detects')
    play_fps = max(1.0, fps * float(PLAYBACK_SPEED))
    print(
        f'Video: {width}x{height} at {fps:.2f} FPS; '
        f'playback {PLAYBACK_SPEED:g}x (~{play_fps:.1f} FPS); ROI={rx, ry, rx2, ry2}'
    )

    try:
        while True:
            if REALTIME_SKIP_FRAMES:
                target = int((time.perf_counter() - start) * play_fps)
                while source_frame < target:
                    if not cap.grab():
                        break
                    source_frame += 1
                    skipped += 1
            ok, frame = cap.read()
            if not ok:
                break
            source_frame += 1
            processed += 1
            # Drop source frames so timeline advances at PLAYBACK_SPEED.
            drop_n = max(0, int(round(float(PLAYBACK_SPEED))) - 1)
            for _ in range(drop_n):
                if not cap.grab():
                    break
                source_frame += 1
                skipped += 1

            # YOLO only every N frames so preview can stay near source FPS.
            if detect_ticks % max(DETECT_EVERY_N, 1) == 0:
                small = resize_frame(frame, VEHICLE_HEIGHT)
                detections = byte_track(small, vehicle_model)
                sx, sy = width / small.shape[1], height / small.shape[0]
                full = []
                for det in detections:
                    x1, y1, x2, y2 = det['bbox']
                    full.append({
                        **det,
                        'bbox': (
                            max(0, round(x1 * sx)),
                            max(0, round(y1 * sy)),
                            min(width, round(x2 * sx)),
                            min(height, round(y2 * sy)),
                        ),
                    })
                stable = store.update(full, processed)
                lane_vehicles = []
                for v in stable:
                    x1, y1, x2, y2 = v['bbox']
                    center = ((x1 + x2) / 2, (y1 + y2) / 2)
                    if cv2.pointPolygonTest(lane_polygon, center, False) >= 0:
                        lane_vehicles.append(v)
                primary = pick_primary_vehicle(lane_vehicles, preferred_id=primary_id)
                primary_id = primary['stable_id'] if primary is not None else None
            detect_ticks += 1

            focus_vehicles = [primary] if primary is not None else []

            # OCR on a background thread so display is not blocked.
            if (
                ENABLE_OCR
                and primary is not None
                and (detect_ticks == 1 or detect_ticks % OCR_EVERY_N_FRAMES == 0)
            ):
                track = store.tracks[primary['stable_id']]
                if (
                    not track['plate']
                    and processed - track['last_ocr'] >= OCR_RETRY_FRAMES
                ):
                    owner = primary['stable_id']
                    bx1, by1, bx2, by2 = vehicle_plate_band(primary['bbox'], frame.shape)
                    crop = frame[by1:by2, bx1:bx2].copy()
                    track['last_ocr'] = processed
                    with ocr_lock:
                        ocr_pending = (owner, crop, processed)
                        should_start = not ocr_busy
                        if should_start:
                            ocr_busy = True
                    if should_start:
                        threading.Thread(target=ocr_worker, daemon=True).start()

            # Draw on preview-sized frame (faster than full 5MP copy).
            preview = cv2.resize(frame, (save_width, save_height), interpolation=cv2.INTER_AREA)
            sx_p, sy_p = save_width / width, save_height / height
            for v in focus_vehicles:
                x1, y1, x2, y2 = v['bbox']
                px1, py1 = int(x1 * sx_p), int(y1 * sy_p)
                px2, py2 = int(x2 * sx_p), int(y2 * sy_p)
                sid = v['stable_id']
                cv2.rectangle(preview, (px1, py1), (px2, py2), (0, 210, 255), 2)
                if SHOW_OCR_BAND:
                    bx1, by1, bx2, by2 = vehicle_plate_band(v['bbox'], frame.shape)
                    cv2.rectangle(
                        preview,
                        (int(bx1 * sx_p), int(by1 * sy_p)),
                        (int(bx2 * sx_p), int(by2 * sy_p)),
                        (80, 180, 80),
                        1,
                    )
                label = f"ID:{sid} | {v['car_type']} | {store.plate_label(sid)}"
                draw_label(preview, label, (px1, max(40, py1 - 12)), (0, 210, 255), font_scale=0.55)
            poly_prev = np.array(
                [[int(x * sx_p), int(y * sy_p)] for x, y in lane_polygon],
                dtype=np.int32,
            )
            cv2.polylines(preview, [poly_prev], True, (255, 150, 40), 2)

            now = time.perf_counter()
            dt = now - last_show_t
            if dt > 0:
                instant = 1.0 / dt
                display_fps = 0.85 * display_fps + 0.15 * instant if display_fps else instant
            last_show_t = now

            hud = (
                f"Display {display_fps:.1f} FPS | Target {play_fps:.1f} ({PLAYBACK_SPEED:g}x) | "
                f"Frame {source_frame} | Skipped {skipped}"
            )
            draw_label(preview, hud, (12, 36), (0, 255, 255), font_scale=0.55)
            if writer is not None:
                writer.write(preview)
            cv2.imshow(window, preview)

            if processed % 30 == 0:
                plate_ok = 0
                if primary is not None and store.tracks[primary['stable_id']]['plate']:
                    plate_ok = 1
                print(
                    f'Video {source_frame/fps:.1f}s | display {display_fps:.2f} FPS '
                    f'(target {play_fps:.1f} @ {PLAYBACK_SPEED:g}x) | '
                    f'ROI vehicles={len(lane_vehicles)} | '
                    f'showing={len(focus_vehicles)} | plates={plate_ok} | skipped={skipped}'
                )

            if REALTIME_SKIP_FRAMES:
                remaining = start + source_frame / play_fps - time.perf_counter()
                delay = max(1, int(remaining * 1000)) if remaining > 0 else 1
            else:
                delay = max(1, int(1000 / play_fps))
            if cv2.waitKey(delay) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print(f'Finished: {processed} processed frames, {skipped} skipped.')
        if output_path is not None:
            print(f'Saved annotated MP4: {output_path}')


video_path = ROOT / "Entry Lane 4_2026-11-07-163000_2026-11-07-163219.dav"

if __name__ == '__main__':
    # oneDNN can crash this PaddleOCR build on Windows CPU.
    os.environ.setdefault("FLAGS_use_mkldnn", "0")
    os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
    main(video_path)
