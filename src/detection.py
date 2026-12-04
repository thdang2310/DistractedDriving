
from pathlib import Path
from ultralytics import YOLO


class DriverDetector:

    def __init__(self):
        # Locate best.pt
        project_dir = Path(__file__).resolve().parent.parent
        model_path = project_dir / "models" / "weights" / "best.pt"

        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path}"
            )

        # Load YOLO model
        self.model = YOLO(str(model_path))

        # Class names
        self.class_names = self.model.names

        # Confidence threshold
        self.confidence = 0.01
        
        print("YOLO model loaded successfully!")
        print("Classes:", self.class_names)

    def detect(self, frame):
        # Run inference
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            verbose=False
        )

        result = results[0]
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            print(
                f"Class: {class_id} | "
                f"Name: {self.class_names[class_id]} | "
                f"Confidence: {confidence:.3f}"
            )
        # Draw bounding boxes
        annotated_frame = result.plot()

        # Collect detection information
        detections = []

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = self.class_names[class_id]

            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence
            })

        return annotated_frame, detections
