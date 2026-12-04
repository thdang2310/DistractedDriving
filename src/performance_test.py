
import sys
import csv
import time
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

from camera import Camera
from detection import DriverDetector
from face_mesh import FaceMeshDetector


PROJECT_DIR = Path.cwd()
OUTPUT_FILE = PROJECT_DIR / "performance_log.csv"

TEST_DURATION = 300


def main():
    camera = None
    face_mesh = None
    performance_data = []

    try:
        print("Initializing performance test...")

        camera = Camera(0)
        detector = DriverDetector()
        face_mesh = FaceMeshDetector()

        print("Initialization completed.")
        print("Performance test will run for 5 minutes.")
        print("Press Q to stop the test early.")

        start_time = time.perf_counter()
        frame_count = 0

        while time.perf_counter() - start_time < TEST_DURATION:

            frame_start = time.perf_counter()

            camera_start = time.perf_counter()
            frame = camera.read_frame()
            camera_time = time.perf_counter() - camera_start

            if frame is None:
                print("Camera error. Stopping test.")
                break

            yolo_start = time.perf_counter()
            annotated_frame, detections = detector.detect(frame)
            yolo_time = time.perf_counter() - yolo_start

            face_mesh_start = time.perf_counter()
            annotated_frame, ear, mar, is_yawning = face_mesh.process(
                annotated_frame
            )
            face_mesh_time = time.perf_counter() - face_mesh_start

            display_start = time.perf_counter()

            cv2.imshow("Performance Test", annotated_frame)
            key = cv2.waitKey(1) & 0xFF

            display_time = time.perf_counter() - display_start

            total_time = time.perf_counter() - frame_start

            fps = 1 / total_time if total_time > 0 else 0

            frame_count += 1

            performance_data.append({
                "frame": frame_count,
                "timestamp": datetime.now().isoformat(
                    timespec="milliseconds"
                ),
                "fps": fps,
                "camera_ms": camera_time * 1000,
                "yolo_ms": yolo_time * 1000,
                "face_mesh_ms": face_mesh_time * 1000,
                "display_ms": display_time * 1000,
                "total_ms": total_time * 1000
            })

            if frame_count % 100 == 0:
                elapsed = time.perf_counter() - start_time
                print(
                    f"Elapsed: {elapsed:.1f}s | "
                    f"Frames: {frame_count} | "
                    f"FPS: {fps:.2f}"
                )

            if key == ord("q"):
                print("Test stopped by user.")
                break

        if performance_data:
            save_results(performance_data)

        print("Performance test completed.")

    except Exception as error:
        print(f"Performance test error: {error}")

    finally:
        if camera is not None:
            camera.release()

        if face_mesh is not None:
            face_mesh.close()

        cv2.destroyAllWindows()


def save_results(data):
    fieldnames = [
        "frame",
        "timestamp",
        "fps",
        "camera_ms",
        "yolo_ms",
        "face_mesh_ms",
        "display_ms",
        "total_ms"
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)

    fps_values = np.array([row["fps"] for row in data])

    print("\nPERFORMANCE SUMMARY")
    print(f"Total frames: {len(data)}")
    print(f"Average FPS: {np.mean(fps_values):.2f}")
    print(f"FPS standard deviation: {np.std(fps_values):.2f}")
    print(f"Minimum FPS: {np.min(fps_values):.2f}")

    print("\nAVERAGE PROCESSING TIME")

    for key in [
        "camera_ms",
        "yolo_ms",
        "face_mesh_ms",
        "display_ms",
        "total_ms"
    ]:
        values = [row[key] for row in data]
        print(f"{key}: {np.mean(values):.2f} ms")

    print(f"\nCSV saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
