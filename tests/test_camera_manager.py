import numpy as np
import pytest

from unittest.mock import patch, MagicMock

from recallvision.camera.camera_manager import CameraManager


# ============================================================
# 1. INITIALIZATION TESTS
# ============================================================

def test_initialization():
    """Test the initial state of CameraManager."""

    camera = CameraManager(0)

    assert camera.source == 0
    assert camera.cap is None
    assert camera.fps == 0.0
    assert camera.frame_count == 0
    assert camera.width == 0
    assert camera.height == 0
    assert camera.is_connected() is False


def test_initial_resolution():
    """Test resolution before reading any frame."""

    camera = CameraManager(0)

    assert camera.get_resolution() == (0, 0)


# ============================================================
# 2. CONNECTION TESTS
# ============================================================

@patch("recallvision.camera.camera_manager.cv.VideoCapture")
def test_connect_success(mock_video_capture):
    """Test successful camera connection."""

    # Arrange
    mock_cap = mock_video_capture.return_value
    mock_cap.isOpened.return_value = True

    camera = CameraManager(0)

    # Act
    result = camera.connect()

    # Assert
    assert result is True
    assert camera.is_connected() is True
    assert camera.cap is mock_cap

    mock_video_capture.assert_called_once_with(0)


@patch("recallvision.camera.camera_manager.cv.VideoCapture")
def test_connect_failure(mock_video_capture):
    """Test failed camera connection."""

    # Arrange
    mock_cap = mock_video_capture.return_value
    mock_cap.isOpened.return_value = False

    camera = CameraManager(0)

    # Act
    result = camera.connect()

    # Assert
    assert result is False
    assert camera.is_connected() is False
    assert camera.cap is None

    mock_cap.release.assert_called_once()


@patch("recallvision.camera.camera_manager.cv.VideoCapture")
def test_double_connection(mock_video_capture):
    """Verify that connecting twice does not reopen the camera."""

    mock_cap = mock_video_capture.return_value
    mock_cap.isOpened.return_value = True

    camera = CameraManager(0)

    assert camera.connect() is True
    assert camera.connect() is True

    mock_video_capture.assert_called_once_with(0)


@patch("recallvision.camera.camera_manager.cv.VideoCapture")
def test_ip_camera_connection(mock_video_capture):
    """Test IP camera connection with FFmpeg timeouts."""

    import cv2 as cv

    mock_cap = mock_video_capture.return_value
    mock_cap.isOpened.return_value = True

    url = "http://example.test:4747/video"

    camera = CameraManager(
        source=url,
        open_timeout=3000,
        read_timeout=3000
    )

    result = camera.connect()

    assert result is True
    assert camera.is_connected() is True

    mock_video_capture.assert_called_once_with(
        url,
        cv.CAP_FFMPEG,
        [
            cv.CAP_PROP_OPEN_TIMEOUT_MSEC,
            3000,
            cv.CAP_PROP_READ_TIMEOUT_MSEC,
            3000
        ]
    )


# ============================================================
# 3. FRAME READING TESTS
# ============================================================

def test_read_frame_without_connection():
    """Test frame reading without an active connection."""

    camera = CameraManager(0)

    frame = camera.read_frame()

    assert frame is None


def test_read_frame_success():
    """Test successful frame acquisition."""

    # Arrange
    camera = CameraManager(0)

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    camera.cap = MagicMock()
    camera.cap.isOpened.return_value = True
    camera.cap.read.return_value = (True, fake_frame)

    # Act
    frame = camera.read_frame()

    # Assert
    assert frame is not None
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (720, 1280, 3)
    assert frame.dtype == np.uint8
    assert camera.width == 1280
    assert camera.height == 720
    assert camera.get_resolution() == (1280, 720)

    camera.cap.read.assert_called_once()


def test_read_frame_failure():
    """Test a failed frame acquisition."""

    camera = CameraManager(0)

    camera.cap = MagicMock()
    camera.cap.isOpened.return_value = True
    camera.cap.read.return_value = (False, None)

    frame = camera.read_frame()

    assert frame is None
    assert camera.frame_count == 0


def test_read_frame_invalid():
    """Test a successful read status with an invalid frame."""

    camera = CameraManager(0)

    camera.cap = MagicMock()
    camera.cap.isOpened.return_value = True
    camera.cap.read.return_value = (True, None)

    frame = camera.read_frame()

    assert frame is None
    assert camera.frame_count == 0


def test_resolution_update():
    """Test resolution changes between successive frames."""

    camera = CameraManager(0)

    frame_1 = np.zeros((480, 640, 3), dtype=np.uint8)
    frame_2 = np.zeros((720, 1280, 3), dtype=np.uint8)

    camera.cap = MagicMock()
    camera.cap.isOpened.return_value = True

    camera.cap.read.side_effect = [
        (True, frame_1),
        (True, frame_2)
    ]

    camera.read_frame()

    assert camera.get_resolution() == (640, 480)

    camera.read_frame()

    assert camera.get_resolution() == (1280, 720)


# ============================================================
# 4. FPS AND FRAME TIME TESTS
# ============================================================

def test_frame_time():
    """Test frame time calculation."""

    camera = CameraManager(0)
    camera.fps = 25.0

    result = camera.get_frame_time()

    assert result == 40.0


def test_frame_time_zero_fps():
    """Test frame time when FPS equals zero."""

    camera = CameraManager(0)
    camera.fps = 0.0

    result = camera.get_frame_time()

    assert result == 0.0


@patch("recallvision.camera.camera_manager.time.perf_counter")
def test_update_fps(mock_time):
    """Test FPS calculation using simulated time."""

    # Arrange
    camera = CameraManager(0)

    camera.start_time = 100.0
    camera.frame_count = 29

    mock_time.return_value = 101.0

    # Act
    camera.update_fps()

    # Assert
    assert camera.fps == pytest.approx(30.0)
    assert camera.frame_count == 0
    assert camera.start_time == 101.0


@patch("recallvision.camera.camera_manager.time.perf_counter")
def test_update_fps_before_one_second(mock_time):
    """Verify that FPS is not updated before one second."""

    camera = CameraManager(0)

    camera.start_time = 100.0
    camera.frame_count = 10

    mock_time.return_value = 100.5

    camera.update_fps()

    assert camera.fps == 0.0
    assert camera.frame_count == 11
    assert camera.start_time == 100.0


# ============================================================
# 5. RESOURCE MANAGEMENT TESTS
# ============================================================

def test_release_without_connection():
    """Test releasing an already disconnected camera."""

    camera = CameraManager(0)

    camera.release()
    camera.release()

    assert camera.cap is None
    assert camera.is_connected() is False


def test_release_connected_camera():
    """Test resource release with an active camera."""

    camera = CameraManager(0)

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    camera.cap = mock_cap

    camera.release()

    mock_cap.release.assert_called_once()

    assert camera.cap is None
    assert camera.is_connected() is False


def test_double_release():
    """Test that releasing twice is safe."""

    camera = CameraManager(0)

    mock_cap = MagicMock()
    camera.cap = mock_cap

    camera.release()
    camera.release()

    mock_cap.release.assert_called_once()

    assert camera.cap is None


# ============================================================
# 6. RECONNECTION TESTS
# ============================================================

@patch("recallvision.camera.camera_manager.time.sleep")
def test_reconnect_success(mock_sleep):
    """Test successful reconnection on the first attempt."""

    camera = CameraManager(0)

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    with patch.object(camera, "connect", return_value=True) as mock_connect:
        with patch.object(
            camera, "read_frame", return_value=fake_frame
        ) as mock_read:

            result = camera.reconnect(max_attempts=5, delay=2.0)

            assert result is True

            mock_connect.assert_called_once()
            mock_read.assert_called_once()
            mock_sleep.assert_called_once_with(2.0)


@patch("recallvision.camera.camera_manager.time.sleep")
def test_reconnect_failure(mock_sleep):
    """Test reconnection failure after all attempts."""

    camera = CameraManager(0)

    with patch.object(camera, "connect", return_value=False) as mock_connect:

        result = camera.reconnect(max_attempts=5, delay=2.0)

        assert result is False
        assert mock_connect.call_count == 5
        assert mock_sleep.call_count == 5
        assert camera.is_connected() is False


@patch("recallvision.camera.camera_manager.time.sleep")
def test_reconnect_after_multiple_failures(mock_sleep):
    """Test reconnection after two failed attempts."""

    camera = CameraManager(0)

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    with patch.object(
        camera, "connect", side_effect=[False, False, True]
    ) as mock_connect:

        with patch.object(
            camera, "read_frame", return_value=fake_frame
        ) as mock_read:

            result = camera.reconnect(max_attempts=5, delay=2.0)

            assert result is True
            assert mock_connect.call_count == 3
            assert mock_sleep.call_count == 3

            mock_read.assert_called_once()


@patch("recallvision.camera.camera_manager.time.sleep")
def test_reconnect_invalid_frame(mock_sleep):
    """Test reconnection when no valid frame is received."""

    camera = CameraManager(0)

    with patch.object(camera, "connect", return_value=True) as mock_connect:
        with patch.object(
            camera, "read_frame", return_value=None
        ) as mock_read:
            with patch.object(camera, "release") as mock_release:

                result = camera.reconnect(max_attempts=3, delay=2.0)

                assert result is False
                assert mock_connect.call_count == 3
                assert mock_read.call_count == 3
                assert mock_sleep.call_count == 3

                # Initial release + one release per invalid frame
                assert mock_release.call_count == 4


@patch("recallvision.camera.camera_manager.time.sleep")
def test_reconnect_zero_attempts(mock_sleep):
    """Test reconnection with zero allowed attempts."""

    camera = CameraManager(0)

    with patch.object(camera, "connect") as mock_connect:

        result = camera.reconnect(max_attempts=0, delay=2.0)

        assert result is False

        mock_connect.assert_not_called()
        mock_sleep.assert_not_called()