from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
VIDEOS_DIR = ROOT / "videos"

VEHICLE_WEIGHTS = MODELS_DIR / "best.pt"
PLATE_WEIGHTS = MODELS_DIR / "number-plate-yolo26s.pt"
# Fallback if s-weights missing
PLATE_WEIGHTS_FALLBACK = MODELS_DIR / "number-plate-yolo26n.pt"

# Entry Lane 4 source video (DAV works with OpenCV/FFmpeg here)
LANE4_VIDEO = VIDEOS_DIR / "entry_lane_4.dav"
LANE4_VIDEO_FALLBACK = ROOT / "Entry Lane 4_2026-11-07-163000_2026-11-07-163219.dav"

# Map raw YOLO class labels -> dashboard VehicleClass labels
CLASS_ALIASES: dict[str, str] = {
    "sedan": "Sedan",
    "car": "Sedan",
    "suv": "SUV",
    "hatchback": "Hatchback",
    "hatch": "Hatchback",
    "three wheeler": "Three Wheeler",
    "threewheeler": "Three Wheeler",
    "three-wheeler": "Three Wheeler",
    "auto": "Three Wheeler",
    "rickshaw": "Three Wheeler",
    "two wheeler": "Two Wheeler",
    "twowheeler": "Two Wheeler",
    "two-wheeler": "Two Wheeler",
    "motorcycle": "Two Wheeler",
    "motorbike": "Two Wheeler",
    "bike": "Two Wheeler",
    "bicycle": "Two Wheeler",
    "truck": "Truck",
    "lorry": "Truck",
    "van": "Van",
    "pickup": "Pickup Truck",
    "pickup truck": "Pickup Truck",
    "pick-up": "Pickup Truck",
    "bus": "Bus",
}
