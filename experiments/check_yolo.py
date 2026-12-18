from ultralytics import YOLO


def check_yolo():
    """Load YOLO and display model information."""

    # Load pretrained model
    model = YOLO("models/yolo11n.pt")

    print("\n========== YOLO MODEL INFORMATION ==========")

    # Model task
    print(f"Task: {model.task}")

    # Number of classes
    print(f"Number of classes: {len(model.names)}")

    # Model architecture summary
    print("\n========== MODEL SUMMARY ==========")

    model.info()

    # Display available classes
    print("\n========== COCO CLASSES ==========")

    for class_id, class_name in model.names.items():
        print(f"{class_id}: {class_name}")


if __name__ == "__main__":
    check_yolo()