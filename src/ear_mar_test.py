
import cv2
import csv
import time
from pathlib import Path
from datetime import datetime

from camera import Camera
from face_mesh import FaceMeshDetector


PROJECT_DIR = Path.cwd()
OUTPUT_FILE = PROJECT_DIR / "ear_mar_test.csv"

TEST_NAMES = {
    "1": "Natural Blinking",
    "2": "Eye Closure",
    "3": "Yawning",
    "4": "Talking",
    "0": "Rest"
}


def main():
    camera = None
    face_mesh = None

    records = []
    current_test = "Rest"
    test_start_time = time.perf_counter()

    previous_eye_state = False
    previous_yawn_state = False

    eye_detection_count = 0
    yawn_detection_count = 0

    eye_detection_start = None
    yawn_detection_start = None

    try:
        print("Initializing EAR/MAR test...")

        camera = Camera(0)
        face_mesh = FaceMeshDetector()

        print("\nEAR/MAR TEST STARTED")
        print("1: Natural blinking")
        print("2: Eye closure")
        print("3: Yawning")
        print("4: Talking")
        print("0: Rest")
        print("S: Save and stop current test")
        print("Q: Quit and export results")

        while True:
            frame_start = time.perf_counter()

            frame = camera.read_frame()

            if frame is None:
                print("Camera error.")
                break

            annotated_frame, ear, mar, is_yawning = face_mesh.process(
                frame
            )

            current_time = time.perf_counter()
            elapsed = current_time - test_start_time

            eye_closed = (
                ear is not None and ear < face_mesh.EAR_THRESHOLD
            )

            if eye_closed and not previous_eye_state:
                eye_detection_count += 1
                eye_detection_start = current_time

            if not eye_closed:
                eye_detection_start = None

            if is_yawning and not previous_yawn_state:
                yawn_detection_count += 1
                yawn_detection_start = current_time

            if not is_yawning:
                yawn_detection_start = None

            previous_eye_state = eye_closed
            previous_yawn_state = is_yawning

            records.append({
                "timestamp": datetime.now().isoformat(
                    timespec="milliseconds"
                ),
                "test_type": current_test,
                "elapsed_seconds": round(elapsed, 3),
                "ear": ear,
                "mar": mar,
                "eye_closed": int(eye_closed),
                "yawning": int(is_yawning),
                "processing_ms": round(
                    (time.perf_counter() - frame_start) * 1000, 3
                )
            })

            display_frame = annotated_frame.copy()

            cv2.putText(
                display_frame,
                f"TEST: {current_test}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                f"EAR: {ear:.3f}" if ear is not None else "EAR: --",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                f"MAR: {mar:.3f}" if mar is not None else "MAR: --",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                f"Eye closed: {eye_closed}",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255) if eye_closed else (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                f"Yawning: {is_yawning}",
                (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255) if is_yawning else (0, 255, 0),
                2
            )

            cv2.imshow("EAR MAR Experiment", display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key in [ord(k) for k in TEST_NAMES]:
                current_test = TEST_NAMES[chr(key)]
                test_start_time = time.perf_counter()
                previous_eye_state = False
                previous_yawn_state = False

                print(f"Started test: {current_test}")

            elif key == ord("s"):
                current_test = "Rest"
                test_start_time = time.perf_counter()
                previous_eye_state = False
                previous_yawn_state = False
                print("Current test stopped.")

            elif key == ord("q"):
                break

        save_results(records)

    except Exception as error:
        print(f"Test error: {error}")

    finally:
        if camera is not None:
            camera.release()

        if face_mesh is not None:
            face_mesh.close()

        cv2.destroyAllWindows()


def save_results(records):
    if not records:
        print("No data recorded.")
        return

    fieldnames = [
        "timestamp",
        "test_type",
        "elapsed_seconds",
        "ear",
        "mar",
        "eye_closed",
        "yawning",
        "processing_ms"
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print("\nEAR/MAR TEST SUMMARY")

    for test_name in TEST_NAMES.values():
        test_records = [
            row for row in records
            if row["test_type"] == test_name
        ]

        if not test_records:
            continue

        ear_values = [
            row["ear"] for row in test_records
            if row["ear"] is not None
        ]

        mar_values = [
            row["mar"] for row in test_records
            if row["mar"] is not None
        ]

        eye_frames = sum(row["eye_closed"] for row in test_records)
        yawn_frames = sum(row["yawning"] for row in test_records)

        print(f"\n{test_name}")
        print(f"Frames: {len(test_records)}")
        print(f"Eye-closed frames: {eye_frames}")
        print(f"Yawning frames: {yawn_frames}")

        if ear_values:
            print(f"Average EAR: {sum(ear_values) / len(ear_values):.3f}")

        if mar_values:
            print(f"Average MAR: {sum(mar_values) / len(mar_values):.3f}")

    print(f"\nCSV saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
