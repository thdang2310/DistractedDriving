import cv2
from face_mesh import FaceMeshDetector


def main():

    cap = cv2.VideoCapture(0)
    detector = FaceMeshDetector()

    if not cap.isOpened():
        print("Cannot open webcam")
        return

    print("Press Q to quit")

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print("Cannot read webcam frame")
                break

            frame = cv2.flip(frame, 1)

            frame, ear, mar, is_yawning = detector.process(frame)

            if ear is not None:
                print(f"EAR: {ear:.3f}")
            if mar is not None:
                print(f"MAR: {mar:.3f}")
            if is_yawning:
                print("YAWNING DETECTED")

            cv2.imshow("MediaPipe Face Mesh Test", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
