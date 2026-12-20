from typing import Any

from ultralytics.engine.results import Results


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
        
        #Convert class ID to integer
        class_id = int(class_id)
        # Retrieve class name
        class_name = result.names[class_id]
        #Calculate width and height
        width = x2 - x1
        height = y2 - y1 
        # Calculate center coordinates
        center_x = (x1 + x2)/2
        center_y = (y1 + y2)/2
        #Calculate area
        area = width*height
        # Create detection dictionary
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
        #Append detection to the list
        detections.append(detection)
    #Return the detections list
    return detections
