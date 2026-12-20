import json

import torch
from ultralytics import YOLO

from recallvision.detection.detection_parser import extract_detections

MODEL_PATH = "models/yolo11n.pt"
IMAGE_PATH = "data/raw/desk_01.jpeg"
IMAGE_SIZE = 960
CONFIDENCE_THRESHOLD = 0.10



def main() -> None:
    """Run object detection and extract structured results."""

    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(MODEL_PATH)

    results = model.predict(
        source=IMAGE_PATH,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        device=device,
        verbose=False,
        save=False
    )

    result = results[0]

    # Extract structured detections
    detections = extract_detections(result)

    expected_count = (
        len(result.boxes) if result.boxes is not None else 0
    )

    # Display results
    print("\n========== STRUCTURED DETECTIONS ==========")

    print("YOLO detections:", expected_count)
    print("Extracted detections:", len(detections))

    print(json.dumps(detections, indent=4))

    # Validate extraction
    assert len(detections) == expected_count

    for detection in detections:

        assert isinstance(detection["class_id"], int)
        assert isinstance(detection["class_name"], str)
        assert isinstance(detection["confidence"], float)

        assert 0 <= detection["confidence"] <= 1

        assert len(detection["bbox"]) == 4
        assert len(detection["center"]) == 2

        x1, y1, x2, y2 = detection["bbox"]

        assert x1 < x2
        assert y1 < y2

        assert detection["width"] == x2 - x1
        assert detection["height"] == y2 - y1

        assert detection["area"] > 0

    print("\nAll detection checks passed.")


if __name__ == "__main__":
    main()