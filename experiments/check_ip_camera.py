import os
import cv2 as cv
import time
def test_ip_camera(url):

     """Test real-time video capture from an IP camera."""

     cap = cv.VideoCapture(url)

     if not cap.isOpened():
            print("Error: Cannot open camera")
     else :
        frame_count = 0
        fps = 0.0
        start_time = time.perf_counter()
        frame_time = 0.0    
        while(True):
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("Error: Failed to read frame")
                    break
                frame_count += 1
                current_time = time.perf_counter()
                elapsed_time = current_time - start_time
                if elapsed_time >=1.0:
                    fps = frame_count / elapsed_time
                    frame_time = 1000 / fps if fps > 0 else 0.0
                    frame_count = 0
                    start_time = time.perf_counter()
                height,width = frame.shape[:2]
                cv.putText(frame,f"resolution: {width}x{height}",(20,40),cv.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2) 
                cv.putText(
                        frame,
                        f"FPS: {fps:.2f}",
                        (20, 75),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                            )
                cv.putText(
                        frame,
                        f"Frame time: {frame_time:.2f} ms",
                        (20, 110),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                            )
                cv.imshow("RecallVision AI", frame)  
                if cv.waitKey(1) & 0xFF == ord("q"):
                    break 
        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":

    url = os.getenv("CAMERA_URL")
    if not url:
        raise ValueError("CAMERA_URL is not configured")                         
    test_ip_camera(url)