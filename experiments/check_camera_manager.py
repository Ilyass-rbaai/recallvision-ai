import os
import cv2 as cv

from recallvision.camera.camera_manager import CameraManager


if __name__ == "__main__":

    # Get camera URL from environment variables
    url = os.getenv("CAMERA_URL")

    if not url:
        raise ValueError("CAMERA_URL is not configured")

    # Create CameraManager instance
    camera = CameraManager(url)

    try:
        # Connect to the camera
        if not camera.connect():

            print("Initial connection failed.")
            print("Trying to reconnect...")

            if not camera.reconnect():
                raise ConnectionError(
                "Camera unavailable after multiple attempts."
                )

        while True:

            # Read a frame
            frame = camera.read_frame()

            # Check whether the frame is valid
            if frame is None:
                print("Camera connection lost.")

                if not camera.reconnect():
                    print("Unable to restore connection.")
                    break

                continue

            # Get camera information
            width, height = camera.get_resolution()
            fps = camera.fps
            frame_time = camera.get_frame_time()

            # Display resolution
            cv.putText(
                frame,
                f"Resolution: {width}x{height}",
                (20, 40),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display FPS
            cv.putText(
                frame,
                f"FPS: {fps:.2f}",
                (20, 75),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # Display frame time
            cv.putText(
                frame,
                f"Frame time: {frame_time:.2f} ms",
                (20, 110),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            # Show the frame
            cv.imshow("RecallVision AI", frame)

            # Exit when Q is pressed
            if cv.waitKey(1) & 0xFF == ord("q"):
                print("Stopping camera...")
                break

    finally:
        # Release resources
        camera.release()
        cv.destroyAllWindows()

        print("Camera resources released successfully.")