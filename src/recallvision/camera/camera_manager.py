import cv2 as cv
import time
import numpy as np

class CameraManager:
    """Manage video capture and camera resources."""

    def __init__(self, source:str | int,  open_timeout: int = 3000, read_timeout: int = 3000):

        self.source = source
        self.open_timeout = open_timeout
        self.read_timeout = read_timeout

        self.cap = None
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = 0.0
        self.width = 0
        self.height = 0


    def connect(self) -> bool:
        """Open the video source."""

        if self.is_connected():
            return True

        if isinstance(self.source, str) and self.source.startswith(("http://", "https://", "rtsp://")):
            self.cap = cv.VideoCapture(
                self.source,
                cv.CAP_FFMPEG,
                [
                    cv.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    self.open_timeout,

                    cv.CAP_PROP_READ_TIMEOUT_MSEC,
                    self.read_timeout
                ]
                )
        else:
            self.cap = cv.VideoCapture(self.source)

        if not self.cap.isOpened():
            self.release()
            return False

        self.start_time = time.perf_counter()
        self.frame_count = 0
        self.fps = 0.0

        return True

    def is_connected(self) -> bool :

        """Check whether the video source is open."""
        if ((self.cap is not None) and self.cap.isOpened()):

            return True
        else :
            return False

    def release(self) -> None:

        """Release camera resources."""

        if(self.cap is not None):
            self.cap.release()
            self.cap = None

    def get_resolution(self) -> tuple[int,int]:

        
        return self.width,self.height

    def read_frame(self) -> np.ndarray | None:
        """Read a frame from the video source."""

        if not self.is_connected():
            return None

        ret, frame = self.cap.read()

        if not ret or frame is None:
            return None

        self.height, self.width = frame.shape[:2]

        self.update_fps()

        return frame


    def update_fps(self) -> None:
        """Update the measured frames per second."""

        self.frame_count += 1

        current_time = time.perf_counter()
        elapsed_time = current_time - self.start_time

        if elapsed_time >= 1.0:

            self.fps = self.frame_count / elapsed_time

            self.frame_count = 0
            self.start_time = current_time


    def get_frame_time(self) -> float:
        """Return the average frame interval in milliseconds."""

        if self.fps <= 0:
            return 0.0

        return 1000 / self.fps

    def reconnect(self, max_attempts: int = 5, delay: float = 2.0) -> bool:
        """Attempt to reconnect to the video source."""
        self.release()
        atmp = 0
        while(atmp < max_attempts):
            atmp +=1
            print(f"attempts number: {atmp}")
            time.sleep(delay)
            
            if(self.connect()):
                    fr = self.read_frame()
                    if(fr is not None):
                        
                        print("Camera reconnected successfully.")
                     
                        return True
                    print("Connection opened but no valid frame received.")
                    self.release()
        print("Failed to reconnect to camera.")
        
        return False
            