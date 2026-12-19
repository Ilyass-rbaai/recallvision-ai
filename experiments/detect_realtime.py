import os

import cv2 as cv
import torch
from ultralytics import YOLO

from recallvision.camera.camera_manager import CameraManager


MODEL_PATH = "models/yolo11n.pt"
IMAGE_SIZE = 960
CONFIDENCE_THRESHOLD = 0.10
WINDOW_NAME = "RecallVision AI - Real-Time Detection"


def main() -> None:
    """Run real-time object detection."""

    # TODO 1: Get CAMERA_URL from environment variables
    camera_url = os.getenv("CAMERA_URL")
    # TODO 2: Check whether the URL is configured
    if not camera_url:
        raise ValueError("CAMERA_URL is not configured")
    # TODO 3: Select GPU if available, otherwise CPU
    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 0:
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU.")
    # TODO 4: Load YOLO model
    model = YOLO(MODEL_PATH)
    # TODO 5: Create CameraManager instance
    camera =  CameraManager(camera_url)
    try:
        # TODO 6: Connect to camera
        # If connection fails, attempt reconnection
        camera.connect()
        if not camera.connect():
            print("Initial connection failed.")
            print("Trying to reconnect...")

        if not camera.reconnect():
            raise ConnectionError(
            "Camera unavailable after multiple attempts."
            )
        # If reconnection fails, raise ConnectionError

        print("Camera connected successfully.")
        print("Press 'q' to exit.")

        while True:

            # TODO 7: Read a frame
            frame = camera.read_frame()
            # TODO 8: Check whether the frame is valid
            # If invalid, attempt reconnection
            if frame is None:
                print("Camera connection lost.")
                
                if  camera.reconnect():
                    print("Video stream restored.")
                    continue
                print("Unable to restore camera connection.")
                break
            # If reconnection succeeds, continue
            # Otherwise, break
            

            # TODO 9: Run YOLO inference
            results = model.predict(
               source=frame,
                conf=CONFIDENCE_THRESHOLD,
                imgsz=IMAGE_SIZE,
                device=device,
                save=False,
                verbose=False
            )
            # TODO 10: Get annotated frame
            annotated_image = results[0].plot()
            # TODO 11: Display annotated frame
            cv.imshow(WINDOW_NAME, annotated_image)
            # TODO 12: Exit when 'q' is pressed
            key = cv.waitKey(1) & 0xFF
            
            if key == ord("q"):
                break
            

    except KeyboardInterrupt:
        print("Interrupted by user.")

    finally:
        # TODO 13: Release camera resources
        camera.release()
        # TODO 14: Destroy OpenCV windows
        cv.destroyAllWindows()
        print("Resources released successfully.")


if __name__ == "__main__":
    main()