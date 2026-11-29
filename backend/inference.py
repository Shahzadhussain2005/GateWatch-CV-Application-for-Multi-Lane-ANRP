"""Load YOLO weights (OpenVINO preferred) and run vehicle + plate inference."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Max out CPU before importing torch / OpenVINO
_CPU_COUNT = max(1, os.cpu_count() or 4)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", str(_CPU_COUNT))
os.environ.setdefault("OMP_WAIT_POLICY", "ACTIVE")
os.environ.setdefault("OV_CPU_THREADS_NUM", str(_CPU_COUNT))
os.environ.setdefault("OPENVINO_NUM_STREAMS", "1")

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    CLASS_ALIASES,
    MODELS_DIR,
    PLATE_WEIGHTS,
    PLATE_WEIGHTS_FALLBACK,
    VEHICLE_WEIGHTS,
)

vehicle_model: YOLO | None = None
plate_model: YOLO | None = None
ocr_reader = None
vehicle_names: dict[int, str] = {}
plate_names: dict[int, str] = {}

status: dict[str, Any] = {
    "vehicle_loaded": False,
    "plate_loaded": False,
    "ocr_loaded": False,
    "vehicle_path": None,
    "plate_path": None,
    "vehicle_classes": [],
    "backend": None,
    "cpu_threads": _CPU_COUNT,
    "error": None,
}


@dataclass
class VehicleDet:
    vehicle_class: str
    raw_label: str
    confidence: float
    bbox: list[int]


@dataclass
class PlateDet:
    plate: str
    confidence: float
    bbox: list[int]
    ocr_confidence: float


def normalize_class(raw: str) -> str:
    key = re.sub(r"[\s_\-]+", " ", (raw or "").strip().lower())
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    titled = " ".join(w.capitalize() for w in key.split())
    return titled or "Sedan"


def _require(path: Path, label: str) -> Path:
    if not path.is_file() and not path.is_dir():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def _openvino_dir_for(pt_path: Path) -> Path:
    return MODELS_DIR / f"{pt_path.stem}_openvino_model"


def _ensure_openvino(pt_path: Path) -> Path | None:
    """Export .pt -> OpenVINO once, return model dir or None on failure."""
    out_dir = _openvino_dir_for(pt_path)
    if out_dir.is_dir() and any(out_dir.glob("*.xml")):
        return out_dir
    try:
        print(f"[OpenVINO] exporting {pt_path.name} …")
        model = YOLO(str(pt_path), task="detect")
        exported = model.export(
            format="openvino",
            imgsz=640,
            half=False,
            dynamic=False,
            simplify=True,
        )
        exported_path = Path(str(exported))
        if exported_path.is_dir():
            return exported_path
        if out_dir.is_dir():
            return out_dir
    except Exception as exc:
        print(f"[OpenVINO] export failed for {pt_path.name}: {exc}")
    return None


def _load_yolo(pt_path: Path) -> tuple[YOLO, Path, str]:
    """Prefer OpenVINO IR; fall back to PyTorch .pt."""
    ov_dir = _ensure_openvino(pt_path)
    if ov_dir is not None:
        model = YOLO(str(ov_dir), task="detect")
        return model, ov_dir, "openvino"
    model = YOLO(str(pt_path), task="detect")
    return model, pt_path, "pytorch"


def _tune_openvino_cpu() -> None:
    """Ask OpenVINO runtime for full CPU utilization."""
    try:
        from openvino import Core

        core = Core()
        # Hint throughput on CPU for YOLO one-shot predicts
        try:
            core.set_property(
                "CPU",
                {
                    "INFERENCE_NUM_THREADS": str(_CPU_COUNT),
                    "NUM_STREAMS": "1",
                    "AFFINITY": "CORE",
                    "PERFORMANCE_HINT": "LATENCY",
                },
            )
        except Exception:
            # Older / newer property names differ; threads env vars still apply
            pass
        status["openvino_devices"] = core.available_devices
    except Exception as exc:
        status["openvino_tune_error"] = str(exc)


def load_models() -> dict[str, Any]:
    global vehicle_model, plate_model, ocr_reader, vehicle_names, plate_names, status
    try:
        v_pt = _require(VEHICLE_WEIGHTS, "vehicle weights (best.pt)")
        p_pt = PLATE_WEIGHTS if PLATE_WEIGHTS.is_file() else PLATE_WEIGHTS_FALLBACK
        p_pt = _require(p_pt, "plate weights")

        _tune_openvino_cpu()

        vehicle_model, v_path, v_backend = _load_yolo(v_pt)
        plate_model, p_path, p_backend = _load_yolo(p_pt)
        vehicle_names = dict(getattr(vehicle_model, "names", {}) or {})
        plate_names = dict(getattr(plate_model, "names", {}) or {})

        try:
            from rapidocr_onnxruntime import RapidOCR

            # Intra-op threads for ONNX Runtime OCR
            ocr_reader = RapidOCR()
            ocr_ok = True
        except Exception as ocr_exc:
            ocr_reader = None
            ocr_ok = False
            status["ocr_error"] = str(ocr_exc)

        backend = (
            "openvino"
            if v_backend == "openvino" and p_backend == "openvino"
            else f"{v_backend}+{p_backend}"
        )
        status.update(
            {
                "vehicle_loaded": True,
                "plate_loaded": True,
                "ocr_loaded": ocr_ok,
                "vehicle_path": str(v_path),
                "plate_path": str(p_path),
                "vehicle_classes": list(vehicle_names.values()),
                "backend": backend,
                "cpu_threads": _CPU_COUNT,
                "error": None,
            }
        )
        print(
            f"[models] backend={backend} threads={_CPU_COUNT} "
            f"vehicle={v_path.name} plate={p_path.name}"
        )
    except Exception as exc:
        status["error"] = str(exc)
        raise
    return status


def _decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")
    return img


def _preprocess_plate(crop: np.ndarray) -> np.ndarray:
    if crop is None or crop.size == 0:
        return crop
    img = crop
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = max(2.0, 160 / max(h, 1))
    img = cv2.resize(
        img,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_LINEAR,
    )
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _ocr_plate(crop: np.ndarray) -> tuple[str, float]:
    if ocr_reader is None or crop is None or crop.size == 0:
        return "", 0.0
    prepared = _preprocess_plate(crop)
    result, _ = ocr_reader(prepared)
    texts: list[str] = []
    weighted = 0.0
    chars = 0
    for item in result or []:
        if len(item) < 3:
            continue
        text = re.sub(r"[^A-Za-z0-9]", "", str(item[1])).upper()
        conf = float(item[2])
        if text:
            texts.append(text)
            weighted += conf * len(text)
            chars += len(text)
    if not texts or chars == 0:
        return "", 0.0
    return "".join(texts), weighted / chars


def _predict_kwargs(imgsz: int, conf: float) -> dict[str, Any]:
    return {
        "imgsz": imgsz,
        "conf": conf,
        "device": "cpu",
        "verbose": False,
        "half": False,
        "workers": 0,  # avoid nested pools fighting OpenVINO threads
    }


def detect_vehicles(image: np.ndarray, conf: float = 0.25) -> list[VehicleDet]:
    assert vehicle_model is not None
    result = vehicle_model.predict(image, **_predict_kwargs(416, conf))[0]
    out: list[VehicleDet] = []
    if result.boxes is None:
        return out
    for box in result.boxes:
        raw = result.names[int(box.cls.item())]
        out.append(
            VehicleDet(
                vehicle_class=normalize_class(raw),
                raw_label=str(raw),
                confidence=float(box.conf.item()),
                bbox=[int(v) for v in box.xyxy[0].tolist()],
            )
        )
    out.sort(key=lambda d: d.confidence, reverse=True)
    return out


def detect_plates(
    image: np.ndarray,
    conf: float = 0.15,
    *,
    do_ocr: bool = True,
    offset: tuple[int, int] = (0, 0),
) -> list[PlateDet]:
    assert plate_model is not None
    result = plate_model.predict(image, **_predict_kwargs(512, conf))[0]
    out: list[PlateDet] = []
    if result.boxes is None:
        return out
    h, w = image.shape[:2]
    ox, oy = offset
    for box in result.boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = image[y1:y2, x1:x2]
        text, ocr_conf = _ocr_plate(crop) if do_ocr else ("", 0.0)
        out.append(
            PlateDet(
                plate=text or ("UNREAD" if do_ocr else ""),
                confidence=float(box.conf.item()),
                bbox=[x1 + ox, y1 + oy, x2 + ox, y2 + oy],
                ocr_confidence=ocr_conf,
            )
        )
    out.sort(key=lambda d: d.confidence, reverse=True)
    return out


def detect_frame_fast(
    image: np.ndarray,
    *,
    vehicle_conf: float = 0.25,
    plate_conf: float = 0.15,
    do_ocr: bool = True,
    run_plates: bool = True,
) -> tuple[list[VehicleDet], list[PlateDet]]:
    """OpenVINO vehicle detect; plate YOLO only on top vehicle crop (much faster)."""
    vehicles = detect_vehicles(image, vehicle_conf)
    if not run_plates or not vehicles:
        return vehicles, []

    # Search plates inside the strongest vehicle box (+ padding)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = vehicles[0].bbox
    pad_x = int((x2 - x1) * 0.08)
    pad_y = int((y2 - y1) * 0.08)
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return vehicles, []
    plates = detect_plates(crop, plate_conf, do_ocr=do_ocr, offset=(x1, y1))
    return vehicles, plates


def run_frame(data: bytes, lane: int = 1) -> dict[str, Any]:
    image = _decode_image(data)
    vehicles, plates = detect_frame_fast(image, do_ocr=True)
    top_v = vehicles[0] if vehicles else None
    top_p = plates[0] if plates else None
    return {
        "lane": lane,
        "vehicle": None
        if top_v is None
        else {
            "vehicleClass": top_v.vehicle_class,
            "rawLabel": top_v.raw_label,
            "confidence": top_v.confidence,
            "bbox": top_v.bbox,
        },
        "plate": None
        if top_p is None
        else {
            "plate": top_p.plate,
            "confidence": top_p.confidence,
            "ocrConfidence": top_p.ocr_confidence,
            "bbox": top_p.bbox,
        },
        "vehicles": [
            {
                "vehicleClass": v.vehicle_class,
                "rawLabel": v.raw_label,
                "confidence": v.confidence,
                "bbox": v.bbox,
            }
            for v in vehicles
        ],
        "plates": [
            {
                "plate": p.plate,
                "confidence": p.confidence,
                "ocrConfidence": p.ocr_confidence,
                "bbox": p.bbox,
            }
            for p in plates
        ],
        "imageSize": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "backend": status.get("backend"),
    }
