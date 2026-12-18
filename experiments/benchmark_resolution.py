import cv2 as cv
import torch
import statistics

from ultralytics import YOLO


def benchmark_resolution(image_path: str):
    """Evaluate the impact of input resolution."""

    model = YOLO("models/yolo11n.pt")

    image = cv.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    device = 0 if torch.cuda.is_available() else "cpu"

    sizes = [320, 480, 640, 800, 960, 1280]

    confidence = 0.10

    for size in sizes:

        print(f"\n{'=' * 50}")
        print(f"Image size: {size}")
        print(f"Confidence: {confidence}")
        print("=" * 50)

        try:

            # Warm-up
            for _ in range(3):

                model.predict(
                    source=image,
                    imgsz=size,
                    conf=confidence,
                    device=device,
                    verbose=False,
                    save=False
                )

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            inference_times = []

            # Benchmark
            for _ in range(10):

                results = model.predict(
                    source=image,
                    imgsz=size,
                    conf=confidence,
                    device=device,
                    verbose=False,
                    save=False
                )

                result = results[0]

                inference_times.append(
                    result.speed["inference"]
                )

            # Performance metrics
            avg_inference = statistics.mean(inference_times)

            print(f"Detected objects: {len(result.boxes)}")

            print(
                f"Average inference: "
                f"{avg_inference:.2f} ms"
            )

            print(
                f"Theoretical inference FPS: "
                f"{1000 / avg_inference:.2f}"
            )

            # GPU memory
            if torch.cuda.is_available():

                peak_memory = (
                    torch.cuda.max_memory_allocated()
                    / (1024 ** 2)
                )

                print(f"Peak VRAM: {peak_memory:.2f} MiB")

            # Detected objects
            print("\nDetections:")

            for box in result.boxes:

                class_id = int(box.cls.item())
                class_name = result.names[class_id]
                score = box.conf.item()

                print(f"{class_name:<15} {score:.4f}")

            # Display annotated image
            annotated_image = result.plot()

            cv.namedWindow(
                "RecallVision AI - Resolution Benchmark",
                cv.WINDOW_NORMAL
            )

            cv.imshow(
                "RecallVision AI - Resolution Benchmark",
                annotated_image
            )

            key = cv.waitKey(0)

            if key & 0xFF == ord("q"):
                break

        except torch.cuda.OutOfMemoryError:

            print(f"Insufficient GPU memory for size {size}")

            torch.cuda.empty_cache()
            break

    cv.destroyAllWindows()


if __name__ == "__main__":

    benchmark_resolution("data/raw/desk_01.jpeg")