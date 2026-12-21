import json
from unittest.mock import MagicMock

import pytest
import torch

from recallvision.detection.detection_parser import extract_detections


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def mock_single_detection():
    """Create a YOLO result containing one detection."""

    result = MagicMock()

    result.names = {
        63: "laptop"
    }

    result.boxes.data = torch.tensor(
        [
            [100, 50, 300, 250, 0.95, 63]
        ],
        dtype=torch.float32
    )

    result.boxes.__len__.return_value = 1

    return result


@pytest.fixture
def mock_multiple_detections():
    """Create a YOLO result containing multiple detections."""

    result = MagicMock()

    result.names = {
        63: "laptop",
        41: "cup",
        64: "mouse"
    }

    result.boxes.data = torch.tensor(
        [
            [100, 50, 300, 250, 0.95, 63],
            [400, 100, 500, 300, 0.75, 41],
            [600, 200, 750, 280, 0.45, 64]
        ],
        dtype=torch.float32
    )

    result.boxes.__len__.return_value = 3

    return result


@pytest.fixture
def mock_empty_detections():
    """Create a YOLO result containing zero detections."""

    result = MagicMock()

    result.names = {}

    result.boxes.data = torch.empty(
        (0, 6),
        dtype=torch.float32
    )

    result.boxes.__len__.return_value = 0

    return result


@pytest.fixture
def mock_missing_boxes():
    """Create a YOLO result without bounding boxes."""

    result = MagicMock()

    result.names = {}
    result.boxes = None

    return result


# ============================================================
# Basic extraction tests
# ============================================================

def test_single_detection(mock_single_detection):
    """Test extraction of a single detection."""

    detections = extract_detections(mock_single_detection)

    assert isinstance(detections, list)
    assert len(detections) == 1

    detection = detections[0]

    assert isinstance(detection, dict)

    assert detection["class_id"] == 63
    assert detection["class_name"] == "laptop"

    assert detection["confidence"] == pytest.approx(0.95)

    assert detection["bbox"] == [
        100.0, 50.0, 300.0, 250.0
    ]

    assert detection["center"] == [200.0, 150.0]

    assert detection["width"] == 200.0
    assert detection["height"] == 200.0
    assert detection["area"] == 40000.0


def test_multiple_detections(mock_multiple_detections):
    """Test extraction of multiple detections."""

    detections = extract_detections(mock_multiple_detections)

    assert isinstance(detections, list)
    assert len(detections) == 3

    assert detections[0]["class_name"] == "laptop"
    assert detections[1]["class_name"] == "cup"
    assert detections[2]["class_name"] == "mouse"

    assert detections[0]["confidence"] == pytest.approx(0.95)
    assert detections[1]["confidence"] == pytest.approx(0.75)
    assert detections[2]["confidence"] == pytest.approx(0.45)


def test_empty_detections(mock_empty_detections):
    """Test extraction when no objects are detected."""

    detections = extract_detections(mock_empty_detections)

    assert isinstance(detections, list)
    assert detections == []


def test_missing_boxes(mock_missing_boxes):
    """Test extraction when bounding boxes are None."""

    detections = extract_detections(mock_missing_boxes)

    assert isinstance(detections, list)
    assert detections == []


# ============================================================
# Data structure tests
# ============================================================

def test_detection_keys(mock_single_detection):
    """Test that all expected dictionary keys exist."""

    detections = extract_detections(mock_single_detection)

    expected_keys = {
        "class_id",
        "class_name",
        "confidence",
        "bbox",
        "center",
        "width",
        "height",
        "area"
    }

    assert set(detections[0].keys()) == expected_keys


def test_detection_data_types(mock_multiple_detections):
    """Test that extracted values use native Python types."""

    detections = extract_detections(mock_multiple_detections)

    for detection in detections:

        assert isinstance(detection["class_id"], int)
        assert isinstance(detection["class_name"], str)
        assert isinstance(detection["confidence"], float)

        assert isinstance(detection["bbox"], list)
        assert isinstance(detection["center"], list)

        assert isinstance(detection["width"], float)
        assert isinstance(detection["height"], float)
        assert isinstance(detection["area"], float)

        assert all(
            isinstance(value, float)
            for value in detection["bbox"]
        )

        assert all(
            isinstance(value, float)
            for value in detection["center"]
        )


def test_detection_coordinate_lengths(mock_multiple_detections):
    """Test bounding box and center coordinate lengths."""

    detections = extract_detections(mock_multiple_detections)

    for detection in detections:

        assert len(detection["bbox"]) == 4
        assert len(detection["center"]) == 2


# ============================================================
# Geometry tests
# ============================================================

def test_bounding_box_coordinates(mock_multiple_detections):
    """Test extraction of XYXY coordinates."""

    detections = extract_detections(mock_multiple_detections)

    assert detections[0]["bbox"] == [
        100.0, 50.0, 300.0, 250.0
    ]

    assert detections[1]["bbox"] == [
        400.0, 100.0, 500.0, 300.0
    ]

    assert detections[2]["bbox"] == [
        600.0, 200.0, 750.0, 280.0
    ]


def test_bounding_box_dimensions(mock_multiple_detections):
    """Test bounding box width and height calculations."""

    detections = extract_detections(mock_multiple_detections)

    assert detections[0]["width"] == 200.0
    assert detections[0]["height"] == 200.0

    assert detections[1]["width"] == 100.0
    assert detections[1]["height"] == 200.0

    assert detections[2]["width"] == 150.0
    assert detections[2]["height"] == 80.0


def test_center_coordinates(mock_multiple_detections):
    """Test object center calculations."""

    detections = extract_detections(mock_multiple_detections)

    assert detections[0]["center"] == [200.0, 150.0]
    assert detections[1]["center"] == [450.0, 200.0]
    assert detections[2]["center"] == [675.0, 240.0]


def test_bounding_box_area(mock_multiple_detections):
    """Test bounding box area calculations."""

    detections = extract_detections(mock_multiple_detections)

    assert detections[0]["area"] == 40000.0
    assert detections[1]["area"] == 20000.0
    assert detections[2]["area"] == 12000.0


def test_decimal_coordinates():
    """Test extraction with floating-point coordinates."""

    result = MagicMock()

    result.names = {
        41: "cup"
    }

    result.boxes.data = torch.tensor(
        [
            [10.5, 20.25, 110.75, 220.5, 0.85, 41]
        ],
        dtype=torch.float32
    )

    result.boxes.__len__.return_value = 1

    detections = extract_detections(result)

    detection = detections[0]

    assert detection["bbox"] == pytest.approx(
        [10.5, 20.25, 110.75, 220.5]
    )

    assert detection["width"] == pytest.approx(100.25)
    assert detection["height"] == pytest.approx(200.25)

    assert detection["center"] == pytest.approx(
        [60.625, 120.375]
    )

    assert detection["area"] == pytest.approx(20075.0625)


# ============================================================
# Confidence tests
# ============================================================

@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.10, 0.40, 0.70, 0.95, 1.0]
)
def test_confidence_values(confidence):
    """Test preservation of different confidence values."""

    result = MagicMock()

    result.names = {
        63: "laptop"
    }

    result.boxes.data = torch.tensor(
        [
            [100, 50, 300, 250, confidence, 63]
        ],
        dtype=torch.float32
    )

    result.boxes.__len__.return_value = 1

    detections = extract_detections(result)

    assert len(detections) == 1

    assert detections[0]["confidence"] == pytest.approx(
        confidence
    )


# ============================================================
# Additional behavior tests
# ============================================================

def test_same_class_multiple_objects():
    """Test extraction of multiple objects of the same class."""

    result = MagicMock()

    result.names = {
        41: "cup"
    }

    result.boxes.data = torch.tensor(
        [
            [10, 20, 100, 150, 0.95, 41],
            [200, 100, 350, 300, 0.80, 41],
            [400, 200, 500, 400, 0.65, 41]
        ],
        dtype=torch.float32
    )

    result.boxes.__len__.return_value = 3

    detections = extract_detections(result)

    assert len(detections) == 3

    for detection in detections:
        assert detection["class_name"] == "cup"
        assert detection["class_id"] == 41

    assert detections[0]["bbox"] != detections[1]["bbox"]
    assert detections[1]["bbox"] != detections[2]["bbox"]


def test_json_serialization(mock_multiple_detections):
    """Test compatibility with JSON serialization."""

    detections = extract_detections(mock_multiple_detections)

    serialized = json.dumps(detections, allow_nan=False)

    assert isinstance(serialized, str)

    deserialized = json.loads(serialized)

    assert deserialized == detections


def test_original_tensor_preserved(mock_multiple_detections):
    """Test that extraction does not modify the original tensor."""

    original_tensor = mock_multiple_detections.boxes.data.clone()

    extract_detections(mock_multiple_detections)

    assert torch.equal(
        original_tensor,
        mock_multiple_detections.boxes.data
    )


def test_independent_detections(mock_multiple_detections):
    """Test that detection dictionaries are independent."""

    detections = extract_detections(mock_multiple_detections)

    assert detections[0] is not detections[1]
    assert detections[1] is not detections[2]

    detections[0]["class_name"] = "modified"

    assert detections[1]["class_name"] == "cup"
    assert detections[2]["class_name"] == "mouse"