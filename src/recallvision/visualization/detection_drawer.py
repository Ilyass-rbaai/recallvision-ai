from typing import Any
import cv2 as cv
import numpy as np


# Confidence thresholds
HIGH_CONFIDENCE = 0.70
MEDIUM_CONFIDENCE = 0.40


# Colors in BGR format
HIGH_CONFIDENCE_COLOR = (0, 200, 0)
MEDIUM_CONFIDENCE_COLOR = (0, 165, 255)
LOW_CONFIDENCE_COLOR = (0, 0, 255)
# Drawing settings
BOX_THICKNESS = 2
CENTER_RADIUS = 5
CENTER_THICKNESS = -1
# Label settings
FONT = cv.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2
LABEL_PADDING = 5

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

def get_confidence_color(
    confidence: float,
) -> tuple[int, int, int]:
    """
    Return a BGR color based on detection confidence.

    Args:
        confidence: Detection confidence between 0 and 1.

    Returns:
        A BGR color tuple.

    Raises:
        ValueError: If confidence is outside the valid range.
    """

    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    if confidence >= HIGH_CONFIDENCE:
        return HIGH_CONFIDENCE_COLOR

    if confidence >= MEDIUM_CONFIDENCE:
        return MEDIUM_CONFIDENCE_COLOR

    return LOW_CONFIDENCE_COLOR  

def draw_detections(
    frame: np.ndarray,
    detections: list[dict[str, Any]]
) -> np.ndarray:
    """
    Draw bounding boxes and object centers on a frame.

    Args:
        frame: Original BGR image.
        detections: List of structured detections.

    Returns:
        A new image containing detection annotations.
    """

    #Create an independent copy of the frame
    annotated_frame = frame.copy()
    #Iterate over detections
    for detection in detections: 
    
        # Extract confidence
        confidence = detection["confidence"]
        #Get color using get_confidence_color()
        confidence_color = get_confidence_color(confidence)
        
        #Extract and round bounding box coordinates
        
        x1, y1, x2, y2 = map(round ,detection["bbox"])
        #Extract and round center coordinates
        
        center_x, center_y = map(round, detection["center"])
        #Draw bounding box
        cv.rectangle(
            annotated_frame,
            (x1,y1),
            (x2, y2),
            confidence_color,
            BOX_THICKNESS
        )
        #Draw filled center circle
        cv.circle(
            annotated_frame,
            (center_x,center_y),
            CENTER_RADIUS,
            confidence_color,
            CENTER_THICKNESS
        )
        class_name = detection["class_name"]
        label = format_detection_label(
            class_name,
            confidence
            )
        draw_label(
            annotated_frame,
            label,
            x1,
            y1,
            confidence_color
            )
    #Return annotated frame

    return annotated_frame
def format_detection_label(
    class_name: str,
    confidence: float
) -> str:
    """
    Format a detection label with class name and confidence.

    Args:
        class_name: Detected object class.
        confidence: Detection confidence between 0 and 1.

    Returns:
        Formatted detection label.

    Raises:
        ValueError: If class name or confidence is invalid.
    """

    #Validate confidence range
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")
    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError("Class name must be a non-empty string.")
    #Check that class_name is not empty
    
    #Remove unnecessary surrounding spaces
    class_name = class_name.strip().capitalize()
    #Return the formatted label
    return f"{class_name} {confidence:.0%}"
    
    
def get_label_size(label: str) -> tuple[int, int, int]:
    """
    Calculate label dimensions including padding.

    Returns:
        Label width, label height and text baseline.
    """

    #Measure text using cv.getTextSize()
    (text_width, text_height), baseline = cv.getTextSize(
        label,
        FONT,
        FONT_SCALE,
        FONT_THICKNESS
    )
    # Calculate label width including padding
    label_width = text_width + 2 * LABEL_PADDING

    #Calculate label height including padding
    # and baseline
    label_height = text_height + baseline + 2 * LABEL_PADDING
    # Return width, height and baseline
    return label_width, label_height, baseline

def get_label_position(
    x1: int,
    y1: int,
    label_width: int,
    label_height: int,
    image_width: int,
    image_height: int
) -> tuple[int, int]:
    """
    Calculate the top-left position of a detection label.

    Args:
        x1: Left coordinate of the bounding box.
        y1: Top coordinate of the bounding box.
        label_width: Label width including padding.
        label_height: Label height including padding.
        image_width: Width of the image.
        image_height: Height of the image.

    Returns:
        The top-left coordinates of the label.

    Raises:
        ValueError: If dimensions are invalid or the
        label cannot fit inside the image.
    """

    #Validate image dimensions
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Invalid image dimensions.")

    #Validate label dimensions
    if label_height <= 0 or label_width <=0: 
        raise ValueError("Invalid label dimensions.")
    # Check whether the label fits inside the image
    if label_height > image_height or label_width > image_width:
        raise ValueError("The label does not fit inside the image.")
    #Calculate the maximum allowed X position
    max_x = image_width - label_width
    #Calculate the maximum allowed Y position
    max_y = image_height - label_height
    #Calculate and clamp label_x
    label_x = max(0, min(x1, max_x))
    #Calculate label_y
    if y1 >= label_height:
        label_y = y1 - label_height
    else:
        label_y = y1
    label_y = max(0, min(label_y, max_y))
    return label_x, label_y

def draw_label(
    frame: np.ndarray,
    label: str,
    x1: int,
    y1: int,
    background_color: tuple[int, int, int]
) -> None:
    """
    Draw a text label with a colored background.

    Args:
        frame: Image to annotate.
        label: Formatted detection label.
        x1: Left bounding box coordinate.
        y1: Top bounding box coordinate.
        background_color: BGR background color.

    Returns:
        None. The frame is modified in-place.
    """

    # Get image dimensions
    image_height, image_width = frame.shape[:2]
    #Get label dimensions and baseline
    label_width, label_height, baseline = get_label_size(label)
    #Calculate label position
    label_x, label_y = get_label_position(
        x1,
        y1,
        label_width,
        label_height,
        image_width,
        image_height
    )
    #Select text color
    if background_color == LOW_CONFIDENCE_COLOR:
        text_color = WHITE
    else:
        text_color = BLACK
    #Draw filled background rectangle
    cv.rectangle(
        frame,
        (label_x, label_y),
        (
            label_x + label_width -1,
            label_y + label_height -1
        ),
        background_color,
        cv.FILLED
    )
    #Calculate text coordinates
    text_x = label_x + LABEL_PADDING
    text_y = (
        label_y
        + label_height
        - LABEL_PADDING
        - baseline
        )
    #Draw text using cv.putText()
    cv.putText(
        frame,
        label,
        (text_x, text_y),
        FONT,
        FONT_SCALE,
        text_color,
        FONT_THICKNESS,
        cv.LINE_AA
)