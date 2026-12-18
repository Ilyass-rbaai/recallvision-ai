import cv2 as cv
import torch

from ultralytics import YOLO


def detect_image(image_path: str, confidence: float = 0.25, image_size: int = 640):
    """Detect objects in a static image using YOLO11n."""

    # Load the model
    model = YOLO("models/yolo11n.pt")

    # Select the device
    device = 0 if torch.cuda.is_available() else "cpu"

    print(f"Selected device: {device}")

    # Load the image
    image = cv.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Cannot load image: {image_path}"
        )

    # Get original resolution
    height, width = image.shape[:2]

    print(f"Original resolution: {width}x{height}")

    # Run inference
    results = model.predict(
    source=image,
    conf=confidence,
    imgsz=image_size,
    device=device,
    save=False,
    verbose=True
    )

    # Get the first result
    result = results[0]

    # Count detected objects
    print(f"Detected objects: {len(result.boxes)}")

    # Display inference statistics
    print(f"Speed: {result.speed}")

    # Draw predictions
    annotated_image = result.plot()

    # Display the result
    cv.namedWindow("RecallVision AI - Detection", cv.WINDOW_NORMAL)
    cv.resizeWindow("RecallVision AI - Detection", 1280, 720)

    cv.imshow("RecallVision AI - Detection", annotated_image)

    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    detect_image("data/raw/desk_01.jpeg")