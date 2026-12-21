import os

import cv2 as cv
import torch
from ultralytics import YOLO
import time
from collections import Counter

from recallvision.detection.detection_parser import extract_detections
from recallvision.camera.camera_manager import CameraManager
from recallvision.visualization.detection_drawer import draw_detections

MODEL_PATH = "models/yolo11n.pt"
IMAGE_SIZE = 960
CONFIDENCE_THRESHOLD = 0.10
WINDOW_NAME = "RecallVision AI - Real-Time Detection"


def main() -> None:
    """Run real-time object detection."""

    # Get CAMERA_URL from environment variables
    camera_url = os.getenv("CAMERA_URL")
    # Check whether the URL is configured
    if not camera_url:
        raise ValueError("CAMERA_URL is not configured")
    #  Select GPU if available, otherwise CPU
    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 0:
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU.")
    # Load YOLO model
    model = YOLO(MODEL_PATH)
    # Create CameraManager instance
    camera =  CameraManager(camera_url)
    try:
        #Connect to camera
        # If connection fails, attempt reconnection
        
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
        last_log_time = time.perf_counter()
        while True:

            #Read a frame
            frame = camera.read_frame()
            #Check whether the frame is valid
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
            

            #Run YOLO inference
            results = model.predict(
               source=frame,
                conf=CONFIDENCE_THRESHOLD,
                imgsz=IMAGE_SIZE,
                device=device,
                save=False,
                verbose=False
            )
            result = results[0]
            #Extract structured detections
            detections = extract_detections(result)


            #Count detected objects
            object_count = len(detections)

            #Extract class names using list comprehension
            class_names = [detection["class_name"] for detection in detections]

            #Count occurrences using Counter
            class_counts = Counter(class_names)
            #Get annotated image
            annotated_image = draw_detections(frame, detections)

            #Display object count using cv.putText()
            cv.putText(
                annotated_image,
                f"Detections: {object_count}",
                (20, 40),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv.LINE_AA
            )
            current_time = time.perf_counter()
            if current_time - last_log_time >= 1.0:
                print("\n========== SCENE SUMMARY ==========")
                print(f"Detected objects: {object_count}")
                print(f"Classes: {dict(class_counts)}")
                last_log_time = current_time
            cv.imshow(WINDOW_NAME, annotated_image)    
            # Exit when 'q' is pressed
            key = cv.waitKey(1) & 0xFF
            
            if key == ord("q"):
                break
            

    except KeyboardInterrupt:
        print("Interrupted by user.")

    finally:
        #Release camera resources
        camera.release()
        #Destroy OpenCV windows
        cv.destroyAllWindows()
        print("Resources released successfully.")


if __name__ == "__main__":
    main()