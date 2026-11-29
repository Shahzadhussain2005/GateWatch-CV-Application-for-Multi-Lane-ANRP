"""Export YOLO .pt weights to OpenVINO for full-CPU inference."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from ultralytics import YOLO

from config import MODELS_DIR, PLATE_WEIGHTS, PLATE_WEIGHTS_FALLBACK, VEHICLE_WEIGHTS


def export_one(pt_path: Path) -> Path:
    if not pt_path.is_file():
        raise FileNotFoundError(pt_path)
    out_dir = MODELS_DIR / f"{pt_path.stem}_openvino_model"
    if out_dir.is_dir() and any(out_dir.glob("*.xml")):
        print(f"Already exported: {out_dir}")
        return out_dir
    print(f"Exporting {pt_path.name} -> OpenVINO …")
    model = YOLO(str(pt_path), task="detect")
    # imgsz kept modest for CPU throughput
    exported = model.export(format="openvino", imgsz=640, half=False, dynamic=False)
    print(f"Done: {exported}")
    return Path(str(exported))


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    export_one(VEHICLE_WEIGHTS)
    plate = PLATE_WEIGHTS if PLATE_WEIGHTS.is_file() else PLATE_WEIGHTS_FALLBACK
    export_one(plate)
    print("OpenVINO export complete.")


if __name__ == "__main__":
    main()
