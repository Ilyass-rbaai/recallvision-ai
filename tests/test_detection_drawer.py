import cv2 as cv
import numpy as np
import pytest

from recallvision.visualization.detection_drawer import (
    get_confidence_color,
    format_detection_label,
    get_label_size,
    get_label_position,
    draw_label,
    draw_detections,
    HIGH_CONFIDENCE_COLOR,
    MEDIUM_CONFIDENCE_COLOR,
    LOW_CONFIDENCE_COLOR,
    FONT,
    FONT_SCALE,
    FONT_THICKNESS,
    LABEL_PADDING,
    BLACK,
    WHITE,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def empty_frame():
    """Create a synthetic black BGR image."""

    return np.zeros((600, 1000, 3), dtype=np.uint8)


@pytest.fixture
def single_detection():
    """Create a single synthetic detection."""

    return {
        "class_name": "laptop",
        "confidence": 0.95,
        "bbox": [50.2, 150.3, 300.4, 450.1],
        "center": [175.3, 300.2],
    }


@pytest.fixture
def multiple_detections():
    """Create synthetic detections with different confidence levels."""

    return [
        {
            "class_name": "laptop",
            "confidence": 0.95,
            "bbox": [50.2, 150.3, 300.4, 450.1],
            "center": [175.3, 300.2],
        },
        {
            "class_name": "cup",
            "confidence": 0.55,
            "bbox": [375, 150, 625, 450],
            "center": [500, 300],
        },
        {
            "class_name": "mouse",
            "confidence": 0.20,
            "bbox": [700, 150, 950, 450],
            "center": [825, 300],
        },
    ]


# ============================================================
# Confidence color tests
# ============================================================

@pytest.mark.parametrize(
    "confidence, expected_color",
    [
        (0.00, (0, 0, 255)),
        (0.10, (0, 0, 255)),
        (0.39, (0, 0, 255)),
        (0.40, (0, 165, 255)),
        (0.55, (0, 165, 255)),
        (0.69, (0, 165, 255)),
        (0.70, (0, 200, 0)),
        (0.95, (0, 200, 0)),
        (1.00, (0, 200, 0)),
    ],
)
def test_confidence_color(confidence, expected_color):
    """Test confidence-based color selection."""

    color = get_confidence_color(confidence)

    assert color == expected_color


@pytest.mark.parametrize(
    "confidence",
    [-0.01, -1.0, 1.01, 2.0, float("nan")],
)
def test_invalid_confidence_color(confidence):
    """Test rejection of invalid confidence values."""

    with pytest.raises(ValueError):
        get_confidence_color(confidence)


def test_confidence_color_type():
    """Test the returned BGR color type."""

    color = get_confidence_color(0.95)

    assert isinstance(color, tuple)
    assert len(color) == 3

    assert all(isinstance(channel, int) for channel in color)

    assert all(0 <= channel <= 255 for channel in color)


# ============================================================
# Label formatting tests
# ============================================================

@pytest.mark.parametrize(
    "class_name, confidence, expected_label",
    [
        ("laptop", 0.95, "Laptop 95%"),
        ("cup", 0.55, "Cup 55%"),
        ("mouse", 0.20, "Mouse 20%"),
        ("dining table", 0.87, "Dining table 87%"),
        ("  bottle  ", 0.90, "Bottle 90%"),
        ("keyboard", 1.0, "Keyboard 100%"),
        ("book", 0.0, "Book 0%"),
        ("LAPTOP", 0.80, "Laptop 80%"),
        ("cell phone", 0.65, "Cell phone 65%"),
    ],
)
def test_format_detection_label(
    class_name,
    confidence,
    expected_label,
):
    """Test detection label formatting."""

    label = format_detection_label(class_name, confidence)

    assert isinstance(label, str)
    assert label == expected_label


@pytest.mark.parametrize(
    "class_name",
    ["", "   ", "\t", None, 123],
)
def test_invalid_class_name(class_name):
    """Test rejection of invalid class names."""

    with pytest.raises(ValueError):
        format_detection_label(class_name, 0.90)


@pytest.mark.parametrize(
    "confidence",
    [-0.10, 1.05, -1.0, 2.0, float("nan")],
)
def test_invalid_label_confidence(confidence):
    """Test rejection of invalid label confidence values."""

    with pytest.raises(ValueError):
        format_detection_label("laptop", confidence)


def test_label_percentage_rounding():
    """Test confidence percentage rounding."""

    label = format_detection_label("laptop", 0.876)

    assert label == "Laptop 88%"


# ============================================================
# Label size tests
# ============================================================

@pytest.mark.parametrize(
    "label",
    [
        "Laptop 95%",
        "Cup 55%",
        "Mouse 20%",
        "Dining table 87%",
        "Bottle 90%",
        "Keyboard 100%",
        "Book 0%",
    ],
)
def test_label_size(label):
    """Test label dimensions including padding and baseline."""

    width, height, baseline = get_label_size(label)

    (text_width, text_height), expected_baseline = (
        cv.getTextSize(
            label,
            FONT,
            FONT_SCALE,
            FONT_THICKNESS,
        )
    )

    assert width == text_width + 2 * LABEL_PADDING

    assert height == (
        text_height
        + expected_baseline
        + 2 * LABEL_PADDING
    )

    assert baseline == expected_baseline


def test_label_size_types():
    """Test label dimension data types."""

    dimensions = get_label_size("Laptop 95%")

    assert isinstance(dimensions, tuple)
    assert len(dimensions) == 3

    assert all(isinstance(value, int) for value in dimensions)


def test_positive_label_dimensions():
    """Test that label dimensions are positive."""

    width, height, baseline = get_label_size("Laptop 95%")

    assert width > 0
    assert height > 0
    assert baseline >= 0


def test_dynamic_label_width():
    """Test that longer labels require more horizontal space."""

    short_width, _, _ = get_label_size("Cup 55%")

    long_width, _, _ = get_label_size("Dining table 87%")

    assert long_width > short_width


# ============================================================
# Label position tests
# ============================================================

@pytest.mark.parametrize(
    "x1, y1, expected_position",
    [
        (300, 200, (300, 170)),
        (300, 10, (300, 10)),
        (0, 200, (0, 170)),
        (1250, 200, (1130, 170)),
        (0, 0, (0, 0)),
        (1270, 5, (1130, 5)),
        (500, 710, (500, 680)),
        (1500, 900, (1130, 690)),
        (-50, -20, (0, 0)),
        (200, 30, (200, 0)),
    ],
)
def test_label_position(x1, y1, expected_position):
    """Test label positioning near image boundaries."""

    position = get_label_position(
        x1=x1,
        y1=y1,
        label_width=150,
        label_height=30,
        image_width=1280,
        image_height=720,
    )

    assert position == expected_position


@pytest.mark.parametrize(
    "label_width, label_height",
    [
        (0, 30),
        (-10, 30),
        (100, 0),
        (100, -10),
    ],
)
def test_invalid_label_dimensions(
    label_width,
    label_height,
):
    """Test rejection of invalid label dimensions."""

    with pytest.raises(ValueError):

        get_label_position(
            100,
            100,
            label_width,
            label_height,
            1280,
            720,
        )


@pytest.mark.parametrize(
    "image_width, image_height",
    [
        (0, 720),
        (-100, 720),
        (1280, 0),
        (1280, -100),
    ],
)
def test_invalid_image_dimensions(
    image_width,
    image_height,
):
    """Test rejection of invalid image dimensions."""

    with pytest.raises(ValueError):

        get_label_position(
            100,
            100,
            150,
            30,
            image_width,
            image_height,
        )


@pytest.mark.parametrize(
    "label_width, label_height",
    [
        (1500, 30),
        (100, 800),
        (1500, 800),
    ],
)
def test_label_larger_than_image(
    label_width,
    label_height,
):
    """Test rejection of labels larger than the image."""

    with pytest.raises(ValueError):

        get_label_position(
            100,
            100,
            label_width,
            label_height,
            1280,
            720,
        )


def test_label_same_size_as_image():
    """Test a label occupying the entire image."""

    position = get_label_position(
        500,
        300,
        1280,
        720,
        1280,
        720,
    )

    assert position == (0, 0)


# ============================================================
# Draw label tests
# ============================================================

def test_draw_label_modifies_frame(empty_frame):
    """Test that draw_label modifies the frame in-place."""

    original_frame = empty_frame.copy()

    draw_label(
        empty_frame,
        "Laptop 95%",
        100,
        150,
        HIGH_CONFIDENCE_COLOR,
    )

    assert not np.array_equal(empty_frame, original_frame)


def test_draw_label_return_value(empty_frame):
    """Test that draw_label returns None."""

    result = draw_label(
        empty_frame,
        "Laptop 95%",
        100,
        150,
        HIGH_CONFIDENCE_COLOR,
    )

    assert result is None


@pytest.mark.parametrize(
    "background_color",
    [
        HIGH_CONFIDENCE_COLOR,
        MEDIUM_CONFIDENCE_COLOR,
        LOW_CONFIDENCE_COLOR,
    ],
)
def test_label_background_color(
    empty_frame,
    background_color,
):
    """Test that the label background uses the expected color."""

    label = "Laptop 95%"

    _, label_height, _ = get_label_size(label)

    x1 = 100
    y1 = 150

    draw_label(
        empty_frame,
        label,
        x1,
        y1,
        background_color,
    )

    label_y = y1 - label_height

    pixel = tuple(empty_frame[label_y + 1, x1 + 1])

    assert pixel == background_color


@pytest.mark.parametrize(
    "background_color, expected_text_color",
    [
        (HIGH_CONFIDENCE_COLOR, BLACK),
        (MEDIUM_CONFIDENCE_COLOR, BLACK),
        (LOW_CONFIDENCE_COLOR, WHITE),
    ],
)
def test_label_text_color(
    empty_frame,
    background_color,
    expected_text_color,
):
    """Test that the label contains the expected text color."""

    label = "Laptop 95%"

    width, height, _ = get_label_size(label)

    x1 = 100
    y1 = 150

    draw_label(
        empty_frame,
        label,
        x1,
        y1,
        background_color,
    )

    label_region = empty_frame[
        y1 - height:y1,
        x1:x1 + width,
    ]

    text_pixels = np.all(
        label_region == expected_text_color,
        axis=2,
    )

    assert np.any(text_pixels)


def test_draw_label_preserves_outside_region(empty_frame):
    """Test that pixels outside the label remain unchanged."""

    label = "Laptop 95%"

    width, height, _ = get_label_size(label)

    x1 = 100
    y1 = 150

    draw_label(
        empty_frame,
        label,
        x1,
        y1,
        HIGH_CONFIDENCE_COLOR,
    )

    outside_mask = np.ones(
        empty_frame.shape[:2],
        dtype=bool,
    )

    outside_mask[
        y1 - height:y1,
        x1:x1 + width,
    ] = False

    assert np.count_nonzero(empty_frame[outside_mask]) == 0


# ============================================================
# Draw detections tests
# ============================================================

def test_draw_single_detection(
    empty_frame,
    single_detection,
):
    """Test drawing a single detection."""

    annotated_frame = draw_detections(
        empty_frame,
        [single_detection],
    )

    assert isinstance(annotated_frame, np.ndarray)
    assert np.count_nonzero(annotated_frame) > 0


def test_draw_multiple_detections(
    empty_frame,
    multiple_detections,
):
    """Test drawing multiple detections."""

    annotated_frame = draw_detections(
        empty_frame,
        multiple_detections,
    )

    assert np.count_nonzero(annotated_frame) > 0

    assert tuple(annotated_frame[300, 175]) == (
        HIGH_CONFIDENCE_COLOR
    )

    assert tuple(annotated_frame[300, 500]) == (
        MEDIUM_CONFIDENCE_COLOR
    )

    assert tuple(annotated_frame[300, 825]) == (
        LOW_CONFIDENCE_COLOR
    )


def test_output_shape(
    empty_frame,
    multiple_detections,
):
    """Test preservation of image dimensions."""

    annotated_frame = draw_detections(
        empty_frame,
        multiple_detections,
    )

    assert annotated_frame.shape == empty_frame.shape


def test_output_dtype(
    empty_frame,
    multiple_detections,
):
    """Test preservation of image data type."""

    annotated_frame = draw_detections(
        empty_frame,
        multiple_detections,
    )

    assert annotated_frame.dtype == empty_frame.dtype


def test_original_frame_preserved(
    empty_frame,
    multiple_detections,
):
    """Test that the original image remains unchanged."""

    original_frame = empty_frame.copy()

    draw_detections(
        empty_frame,
        multiple_detections,
    )

    assert np.array_equal(empty_frame, original_frame)


def test_independent_frame_memory(
    empty_frame,
    multiple_detections,
):
    """Test that the output uses independent memory."""

    annotated_frame = draw_detections(
        empty_frame,
        multiple_detections,
    )

    assert not np.shares_memory(
        empty_frame,
        annotated_frame,
    )


def test_empty_detections(empty_frame):
    """Test drawing with an empty detection list."""

    annotated_frame = draw_detections(
        empty_frame,
        [],
    )

    assert isinstance(annotated_frame, np.ndarray)

    assert np.array_equal(
        empty_frame,
        annotated_frame,
    )

    assert not np.shares_memory(
        empty_frame,
        annotated_frame,
    )


def test_bounding_box_colors(
    empty_frame,
    multiple_detections,
):
    """Test confidence-based bounding box colors."""

    annotated_frame = draw_detections(
        empty_frame,
        multiple_detections,
    )

    assert tuple(annotated_frame[300, 50]) == (
        HIGH_CONFIDENCE_COLOR
    )

    assert tuple(annotated_frame[300, 375]) == (
        MEDIUM_CONFIDENCE_COLOR
    )

    assert tuple(annotated_frame[300, 700]) == (
        LOW_CONFIDENCE_COLOR
    )


def test_center_colors(
    empty_frame,
    multiple_detections,
):
    """Test confidence-based center colors."""

    annotated_frame = draw_detections(
        empty_frame,
        multiple_detections,
    )

    assert tuple(annotated_frame[300, 175]) == (0, 200, 0)

    assert tuple(annotated_frame[300, 500]) == (0, 165, 255)

    assert tuple(annotated_frame[300, 825]) == (0, 0, 255)


def test_detection_label_rendering(
    empty_frame,
    single_detection,
):
    """Test that draw_detections also renders labels."""

    annotated_frame = draw_detections(
        empty_frame,
        [single_detection],
    )

    label = "Laptop 95%"

    width, height, _ = get_label_size(label)

    label_region = annotated_frame[
        150 - height:150,
        50:50 + width,
    ]

    assert np.count_nonzero(label_region) > 0

    assert tuple(label_region[1, 1]) == (
        HIGH_CONFIDENCE_COLOR
    )


def test_invalid_detection_confidence(
    empty_frame,
    single_detection,
):
    """Test rejection of detections with invalid confidence."""

    single_detection["confidence"] = 1.50

    with pytest.raises(ValueError):

        draw_detections(
            empty_frame,
            [single_detection],
        )


def test_invalid_detection_class_name(
    empty_frame,
    single_detection,
):
    """Test rejection of detections with empty class names."""

    single_detection["class_name"] = ""

    with pytest.raises(ValueError):

        draw_detections(
            empty_frame,
            [single_detection],
        )


# ============================================================
# Boundary drawing tests
# ============================================================

@pytest.mark.parametrize(
    "bbox, center",
    [
        ([0, 0, 250, 180], [125, 90]),
        ([800, 0, 999, 180], [899.5, 90]),
        ([0, 420, 250, 599], [125, 509.5]),
        ([800, 420, 999, 599], [899.5, 509.5]),
        ([400, 200, 600, 400], [500, 300]),
    ],
)
def test_boundary_drawing(empty_frame, bbox, center):
    """Test annotations at image boundaries."""

    detection = {
        "class_name": "laptop",
        "confidence": 0.95,
        "bbox": bbox,
        "center": center,
    }

    annotated_frame = draw_detections(
        empty_frame,
        [detection],
    )

    assert annotated_frame.shape == empty_frame.shape

    assert np.count_nonzero(annotated_frame) > 0

    center_x, center_y = map(round, center)

    assert tuple(
        annotated_frame[center_y, center_x]
    ) == HIGH_CONFIDENCE_COLOR

    assert np.count_nonzero(empty_frame) == 0


def test_label_on_small_image():
    """Test rejection of labels that cannot fit inside an image."""

    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError):

        draw_label(
            frame,
            "Laptop 95%",
            0,
            0,
            HIGH_CONFIDENCE_COLOR,
        )