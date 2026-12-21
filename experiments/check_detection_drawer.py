import cv2 as cv
import numpy as np

from recallvision.visualization.detection_drawer import (
    draw_detections,
    get_confidence_color,
    format_detection_label,
    get_label_size,
    get_label_position,
    FONT,
    FONT_SCALE,
    FONT_THICKNESS,
    LABEL_PADDING
)


def test_colors() -> None:
    """Test confidence-based color selection."""

    test_cases = [
        (0.00, (0, 0, 255)),
        (0.10, (0, 0, 255)),
        (0.39, (0, 0, 255)),
        (0.40, (0, 165, 255)),
        (0.55, (0, 165, 255)),
        (0.69, (0, 165, 255)),
        (0.70, (0, 200, 0)),
        (0.95, (0, 200, 0)),
        (1.00, (0, 200, 0))
    ]

    print("\n========== COLOR TEST ==========")

    for confidence, expected_color in test_cases:

        color = get_confidence_color(confidence)

        assert color == expected_color

        print(f"Confidence: {confidence:.2f} -> BGR: {color}")

    print("\n========== INVALID VALUES ==========")

    for confidence in [-0.1, 1.5]:

        try:
            get_confidence_color(confidence)

        except ValueError as error:
            print(f"Expected error: {error}")

        else:
            raise AssertionError(
                f"Invalid confidence accepted: {confidence}"
            )

    print("Color tests passed.")


def test_drawing() -> None:
    """Test bounding boxes and center visualization."""

    # Create a synthetic image
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)

    # Create synthetic detections
    detections = [
        {
            "class_name": "laptop",
            "confidence": 0.95,
            "bbox": [50.2, 150.3, 300.4, 450.1],
            "center": [175.3, 300.2]
        },
        {
            "class_name": "cup",
            "confidence": 0.55,
            "bbox": [375, 150, 625, 450],
            "center": [500, 300]
        },
        {
            "class_name": "mouse",
            "confidence": 0.20,
            "bbox": [700, 150, 950, 450],
            "center": [825, 300]
        }
    ]

    annotated_frame = draw_detections(frame, detections)

    print("\n========== DRAWING TEST ==========")

    print("Original shape:", frame.shape)
    print("Annotated shape:", annotated_frame.shape)

    # Validate output
    assert isinstance(annotated_frame, np.ndarray)
    assert annotated_frame.shape == frame.shape
    assert annotated_frame.dtype == frame.dtype

    # Validate original image preservation
    assert np.count_nonzero(frame) == 0
    assert not np.shares_memory(frame, annotated_frame)

    print("Original frame preserved.")

    # Validate annotations
    assert np.count_nonzero(annotated_frame) > 0

    # Validate center colors
    assert tuple(annotated_frame[300, 175]) == (0, 200, 0)
    assert tuple(annotated_frame[300, 500]) == (0, 165, 255)
    assert tuple(annotated_frame[300, 825]) == (0, 0, 255)

    print("Center color checks passed.")

    # Validate bounding box colors
    assert tuple(annotated_frame[150, 50]) == (0, 200, 0)
    assert tuple(annotated_frame[150, 375]) == (0, 165, 255)
    assert tuple(annotated_frame[150, 700]) == (0, 0, 255)

    print("Bounding box checks passed.")

    # Validate empty detections
    empty_result = draw_detections(frame, [])

    assert isinstance(empty_result, np.ndarray)
    assert np.array_equal(empty_result, frame)
    assert not np.shares_memory(empty_result, frame)

    print("Empty detections test passed.")
    print("Drawing test passed.")

    # Display annotated image
    cv.imshow("RecallVision AI - Drawing Test", annotated_frame)

    cv.waitKey(0)
    cv.destroyAllWindows()

def test_labels() -> None:
    """Test label formatting and dimensions."""

    print("\n========== LABEL TEST ==========")

    test_cases = [
        ("laptop", 0.95, "Laptop 95%"),
        ("cup", 0.55, "Cup 55%"),
        ("mouse", 0.20, "Mouse 20%"),
        ("dining table", 0.87, "Dining table 87%"),
        ("  bottle  ", 0.90, "Bottle 90%"),
        ("keyboard", 1.0, "Keyboard 100%"),
        ("book", 0.0, "Book 0%")
    ]

    for class_name, confidence, expected in test_cases:

        label = format_detection_label(
            class_name,
            confidence
        )

        assert label == expected

        width, height, baseline = get_label_size(label)

        (text_width, text_height), expected_baseline = cv.getTextSize(
            label,
            FONT,
            FONT_SCALE,
            FONT_THICKNESS
        )

        assert width == text_width + 2 * LABEL_PADDING

        assert height == (
            text_height + expected_baseline + 2 * LABEL_PADDING
        )

        assert baseline == expected_baseline

        print(
            f"{label:<20} "
            f"Width: {width} | "
            f"Height: {height} | "
            f"Baseline: {baseline}"
        )

    print("Label tests passed.")

    # Test dynamic width
    short_width, _, _ = get_label_size("Cup 55%")
    long_width, _, _ = get_label_size("Dining table 87%")

    assert long_width > short_width

    print("Dynamic label width test passed.")

    # Test invalid inputs
    invalid_cases = [
        ("", 0.80),
        ("    ", 0.75),
        ("laptop", -0.10),
        ("mouse", 1.05)
    ]

    for class_name, confidence in invalid_cases:

        try:
            format_detection_label(class_name, confidence)

        except ValueError as error:
            print(f"Expected error: {error}")

        else:
            raise AssertionError("Invalid input accepted.")

    print("Invalid label tests passed.")

def test_label_position() -> None:
    """Test label positioning near image boundaries."""

    print("\n========== LABEL POSITION TEST ==========")

    image_width = 1280
    image_height = 720

    label_width = 150
    label_height = 30

    test_cases = [
        ("Normal position", 300, 200, (300, 170)),
        ("Top border", 300, 10, (300, 10)),
        ("Left border", -20, 200, (0, 170)),
        ("Right border", 1200, 200, (1130, 170)),
        ("Top-left corner", 0, 0, (0, 0)),
        ("Top-right corner", 1270, 5, (1130, 5)),
        ("Bottom border", 500, 710, (500, 680)),
        ("Outside image", 1400, 800, (1130, 690)),
        ("Negative coordinates", -50, -20, (0, 0)),
        ("Exact height", 200, 30, (200, 0))
    ]

    for name, x1, y1, expected in test_cases:

        position = get_label_position(
            x1,
            y1,
            label_width,
            label_height,
            image_width,
            image_height
        )

        print(f"{name:<22} -> {position}")

        assert position == expected, (
            f"{name}: expected {expected}, got {position}"
        )

        label_x, label_y = position

        assert label_x >= 0
        assert label_y >= 0

        assert label_x + label_width <= image_width
        assert label_y + label_height <= image_height

    print("Label position tests passed.")
def test_invalid_label_dimensions() -> None:
    """Test invalid image and label dimensions."""

    print("\n========== INVALID DIMENSIONS TEST ==========")

    invalid_cases = [
        (100, 100, 0, 30, 1280, 720),
        (100, 100, 150, 0, 1280, 720),
        (100, 100, -10, 30, 1280, 720),
        (100, 100, 150, -10, 1280, 720),
        (100, 100, 150, 30, 0, 720),
        (100, 100, 150, 30, 1280, 0),
        (100, 100, 1500, 30, 1280, 720),
        (100, 100, 150, 800, 1280, 720)
    ]

    for params in invalid_cases:

        try:
            get_label_position(*params)

        except ValueError as error:
            print(f"Expected error: {error}")

        else:
            raise AssertionError(
                f"Invalid dimensions accepted: {params}"
            )

    print("Invalid dimension tests passed.")
def test_boundary_drawing() -> None:
    """Test detection drawing near image boundaries."""

    frame = np.zeros((600, 1000, 3), dtype=np.uint8)

    detections = [
        {
            "class_name": "laptop",
            "confidence": 0.95,
            "bbox": [0, 0, 250, 180],
            "center": [125, 90]
        },
        {
            "class_name": "dining table",
            "confidence": 0.55,
            "bbox": [900, 5, 999, 180],
            "center": [949, 92]
        },
        {
            "class_name": "mouse",
            "confidence": 0.20,
            "bbox": [0, 420, 200, 599],
            "center": [100, 509]
        },
        {
            "class_name": "keyboard",
            "confidence": 0.85,
            "bbox": [870, 420, 999, 599],
            "center": [934, 509]
        },
        {
            "class_name": "cell phone",
            "confidence": 0.65,
            "bbox": [400, 230, 600, 400],
            "center": [500, 315]
        }
    ]

    annotated_frame = draw_detections(frame, detections)

    assert annotated_frame.shape == frame.shape
    assert np.count_nonzero(frame) == 0
    assert np.count_nonzero(annotated_frame) > 0

    print("\n========== BOUNDARY DRAWING TEST ==========")
    print("Boundary drawing checks passed.")

    cv.imshow(
        "RecallVision AI - Boundary Test",
        annotated_frame
    )

    cv.waitKey(0)
    cv.destroyAllWindows()    
if __name__ == "__main__":
    test_colors()
    test_labels()
    test_label_position()
    test_invalid_label_dimensions()
    test_drawing()
    test_boundary_drawing()