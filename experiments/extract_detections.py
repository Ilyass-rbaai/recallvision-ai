import json
import torch
from ultralytics import YOLO
from typing import Any
from ultralytics.engine.results import Results

MODEL_PATH = "models/yolo11n.pt"
IMAGE_PATH = "data/raw/desk_01.jpeg"
IMAGE_SIZE = 960
CONFIDENCE_THRESHOLD = 0.10

def extract_detections(result: Results) -> list[dict[str, Any]]:
    """
    Extract structured detections from a YOLO result.

    Args:
        result: YOLO prediction result for one image.

    Returns:
        A list of dictionaries containing detection information.
    """

    # TODO 1: Initialize an empty detections list
    detections = []
    # TODO 2: Handle missing or empty bounding boxes
    if result.boxes is None or len(result.boxes) == 0:
        return []
    # TODO 3: Transfer all bounding boxes to CPU
    # and convert them to a Python list
    boxes = result.boxes.data.cpu().tolist()
    # TODO 4: Iterate over the bounding boxes
    # using sequence unpacking
    for x1, y1, x2, y2, confidence, class_id in boxes:
        
        # TODO 5: Convert class ID to integer
        class_id = int(class_id)
        # TODO 6: Retrieve class name
        class_name = result.names[class_id]
        # TODO 7: Calculate width and height
        width = x2 - x1
        height = y2 - y1 
        # TODO 8: Calculate center coordinates
        center_x = (x1 + x2)/2
        center_y = (y1 + y2)/2
        # TODO 9: Calculate area
        area = width*height
        # TODO 10: Create detection dictionary
        detection = {
            "class_id" : class_id,
            "class_name" : class_name,
            "confidence" : confidence,
            "bbox" : [x1, y1, x2, y2],
            "center" : [center_x, center_y],
            "width" : width,
            "height" : height,
            "area" : area
        }
        # TODO 11: Append detection to the list
        detections.append(detection)
    # TODO 12: Return the detections list
    return detections
    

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