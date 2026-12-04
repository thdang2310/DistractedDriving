import cv2
import mediapipe as mp
import numpy as np
import time

class FaceMeshDetector:

    def __init__(self):

        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Landmark indices của hai mắt
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        self.MOUTH = [13, 14, 78, 308]
        self.EAR_THRESHOLD = 0.20
        self.MAR_THRESHOLD = 0.60
        self.YAWNING_DURATION = 1.25
        self.yawning_start_time = None
    def calculate_ear(self, landmarks, eye_indices, width, height):

        points = []

        for index in eye_indices:
            landmark = landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

        vertical_1 = np.linalg.norm(
            np.array(points[1]) - np.array(points[5])
        )

        vertical_2 = np.linalg.norm(
            np.array(points[2]) - np.array(points[4])
        )

        horizontal = np.linalg.norm(
            np.array(points[0]) - np.array(points[3])
        )

        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

        return ear, points
    def calculate_mar(self, landmarks, width, height):

        # Lấy tọa độ các điểm quanh miệng
        points = []

        for index in self.MOUTH:
            landmark = landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

        # Khoảng cách dọc giữa môi trên và môi dưới
        vertical = np.linalg.norm(
            np.array(points[0]) - np.array(points[1])
        )

        # Khoảng cách ngang giữa hai khóe miệng
        horizontal = np.linalg.norm(
            np.array(points[2]) - np.array(points[3])
        )

        mar = vertical / horizontal

        return mar, points
    def process(self, frame):

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb_frame)

        ear = None
        mar = None
        is_yawning = False
        face_detected = False
    
        if results.multi_face_landmarks:
            face_detected = True
            face_landmarks = results.multi_face_landmarks[0]
            landmarks = face_landmarks.landmark
            mar, mouth_points = self.calculate_mar(
            landmarks, width, height
            )
            is_yawning = False

            if mar >= self.MAR_THRESHOLD:

                if self.yawning_start_time is None:
                    self.yawning_start_time = time.monotonic()

                elapsed = time.monotonic() - self.yawning_start_time

                is_yawning = elapsed >= self.YAWNING_DURATION

            else:
                self.yawning_start_time = None
            left_ear, left_points = self.calculate_ear(
                landmarks, self.LEFT_EYE, width, height
            )

            right_ear, right_points = self.calculate_ear(
                landmarks, self.RIGHT_EYE, width, height
            )

            ear = (left_ear + right_ear) / 2.0

            # Xác định trạng thái mắt
            is_eye_closed = ear <= self.EAR_THRESHOLD

            # Vẽ các điểm quanh mắt
            for point in left_points + right_points:
                cv2.circle(
                    frame, point, 2, (0, 255, 0), -1
                )

            # Hiển thị EAR
            cv2.putText(
                frame,
                f"EAR: {ear:.3f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Hiển thị MAR
            cv2.putText(
                frame,
                f"MAR: {mar:.3f}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )
            if is_yawning:
                yawning_status = "YAWNING"
                yawning_color = (0, 0, 255)
            else:
                yawning_status = "NOT YAWNING"
                yawning_color = (0, 255, 0)
            cv2.putText(
                frame,
                yawning_status,
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                yawning_color,
                2
            )
            # Vẽ các điểm quanh miệng
            for point in mouth_points:
                cv2.circle(
                    frame, point, 3, (255, 255, 0), -1
                )
            # Hiển thị trạng thái mắt
            if is_eye_closed:
                status = "EYES CLOSED"
                color = (0, 0, 255)
            else:
                status = "EYES OPEN"
                color = (0, 255, 0)

            cv2.putText(
                frame,
                status,
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )
            
        return frame, ear, mar, is_yawning, face_detected

    def close(self):
        self.face_mesh.close()
