import time
import sys
import cv2
import pygame

def resource_path(relative_path):
    if getattr(sys, 'frozen', False):
        base_path = Path(sys.executable).parent
    else:
        base_path = Path(__file__).resolve().parent.parent

    return base_path / relative_path
from pathlib import Path
from face_mesh import FaceMeshDetector
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QSizePolicy,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFrame, QSizePolicy
)
from PySide6.QtCore import Qt, QTimer, QDateTime
from PySide6.QtGui import QImage, QPixmap

from camera import Camera
from detection import DriverDetector
from face_mesh import FaceMeshDetector

from database import Database

class DriverMonitoringApp(QMainWindow):

    def __init__(self):
        super().__init__()

        self.db = Database()
        self.session_id = self.db.start_session()
        self.active_warning_alerts = {}
        self.active_danger_alert_id = None

        self.setWindowTitle("Distracted Driving")
        self.resize(1200, 750)

        # Initialize camera
        self.camera = Camera(0)
        self.detector = DriverDetector()
        self.face_mesh = FaceMeshDetector()

        # MediaPipe drowsiness detection
        self.eye_closed_start_time = None
        self.ear_threshold = 0.20
        self.eye_closed_duration = 1.25

        self.drowsy_start_time = None
        self.drowsiness_threshold = 1.25
        self.alert_active = False
        self.alert_start_time = None
        self.alert_times = []
        self.warning_sound_active = False
        self.danger_active = False
        self.danger_acknowledged = False
        self.danger_latched = False
        self.no_driver_start_time = None
        self.no_driver_active = False
        self.active_no_driver_alert_id = None
        pygame.mixer.init()
        project_dir = Path(__file__).resolve().parent.parent
        # warning sound
        sound_path = project_dir / "sounds" / "warning sound.mp3"
        self.alert_sound = pygame.mixer.Sound(str(sound_path))
        # danger sound
        danger_sound_path = project_dir / "sounds" / "danger.mp3"
        self.danger_sound = pygame.mixer.Sound(str(danger_sound_path))
        self.prev_frame_time = time.perf_counter()
        self.fps = 0
        
        #  MAIN WIDGET 
        
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        live_page = QWidget()
        self.tabs.addTab(live_page, "Live Monitoring")

        main_layout = QVBoxLayout(live_page)
        live_page.setStyleSheet("background-color: #FFFFFF;")
        main_layout.setContentsMargins(40, 40, 40, 40)
        main_layout.setSpacing(25)

        history_page = QWidget()
        self.tabs.addTab(history_page, "Monitoring History")

        history_layout = QVBoxLayout(history_page)
        history_layout.setContentsMargins(20, 10, 20, 10)
        history_layout.setSpacing(10)

        history_title = QLabel("MONITORING HISTORY")
        history_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        history_title.setFixedHeight(30)
        history_title.setStyleSheet("""
            color: #2563EB;
            font-size: 24px;
            font-weight: bold;
            padding: 5px;
        """)

        history_layout.addWidget(history_title)

        stats_layout = QHBoxLayout()
        stats_layout.setSpacing(20)

        def create_stat_card(title_text, color):
            card = QFrame()
            card.setStyleSheet("""
                QFrame {
                    background-color: #F8FAFC;
                    border: 1px solid #E2E8F0;
                    border-radius: 10px;
                }
            """)

            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(20, 18, 20, 18)
            card_layout.setSpacing(10)

            title_label = QLabel(title_text)
            title_label.setStyleSheet("""
                color: #64748B;
                font-size: 13px;
                font-weight: bold;
                border: none;
            """)

            value_label = QLabel("0")
            value_label.setStyleSheet(f"""
                color: {color};
                font-size: 30px;
                font-weight: bold;
                border: none;
            """)

            card_layout.addWidget(title_label)
            card_layout.addWidget(value_label)

            return card, value_label

        sessions_card, self.total_sessions_value = create_stat_card(
            "TOTAL SESSIONS", "#2563EB"
        )

        warnings_card, self.total_warnings_value = create_stat_card(
            "TOTAL WARNINGS", "#D97706"
        )

        dangers_card, self.total_dangers_value = create_stat_card(
            "TOTAL DANGERS", "#DC2626"
        )

        stats_layout.addWidget(sessions_card)
        stats_layout.addWidget(warnings_card)
        stats_layout.addWidget(dangers_card)

        history_layout.addLayout(stats_layout)

        sessions_title = QLabel("SESSION HISTORY")
        sessions_title.setStyleSheet("""
            color: #1E293B;
            font-size: 16px;
            font-weight: bold;
            padding: 3px;
        """)

        history_layout.addWidget(sessions_title)

        self.sessions_table = QTableWidget()
        self.sessions_table.setColumnCount(6)
        self.sessions_table.setHorizontalHeaderLabels([
            "Session ID",
            "Start Time",
            "End Time",
            "Duration",
            "Warnings",
            "Dangers"
        ])

        self.sessions_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.sessions_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.sessions_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        self.sessions_table.setSelectionMode(
            QTableWidget.SelectionMode.SingleSelection
        )

        self.sessions_table.cellClicked.connect(
        self.load_alerts_for_session
        )

        self.sessions_table.verticalHeader().setVisible(False)

        history_layout.addWidget(self.sessions_table, 3)

        alerts_title = QLabel("ALERT HISTORY")
        alerts_title.setStyleSheet("""
            color: #1E293B;
            font-size: 16px;
            font-weight: bold;
            padding: 3px;
        """)
        history_layout.addWidget(alerts_title)

        self.alerts_table = QTableWidget()
        self.alerts_table.setColumnCount(6)
        self.alerts_table.setHorizontalHeaderLabels([
            "Level",
            "Warning Type",
            "Reason",
            "Start Time",
            "End Time",
            "Duration"
        ])

        self.alerts_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.alerts_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.alerts_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        self.alerts_table.verticalHeader().setVisible(False)

        history_layout.addWidget(self.alerts_table, 2)

        self.tabs.currentChanged.connect(self.on_tab_changed)
        
        self.tabs.currentChanged.connect(self.on_tab_changed)        
        #  HEADER 
        title = QLabel("DRIVER MONITORING SYSTEM")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("""
            color: #2563EB;
            font-size: 26px;
            font-weight: bold;
            padding: 10px;
        """)

        #  HEADER 
        header_layout = QHBoxLayout()

        self.clock_label = QLabel()
        self.clock_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clock_label.setMinimumWidth(145)
        self.clock_label.setStyleSheet("""
            QLabel {
                color: #1E293B;
                background-color: #F1F5F9;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 17px;
                font-weight: bold;
            }
        """)

        self.session_label = QLabel("Session: 00:00:00")
        self.session_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.session_label.setMinimumWidth(160)
        self.session_label.setStyleSheet("""
            QLabel {
                color: #1E293B;
                background-color: #F1F5F9;
                border: 1px solid #E2E8F0;      
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 15px;
                font-weight: bold;
            }
        """)

        self.session_start_time = time.monotonic()

        self.update_clock()

        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self.update_clock)
        self.clock_timer.start(1000)
        
        title = QLabel("DRIVER MONITORING SYSTEM")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("""
            color: #2563EB;
            font-size: 26px;
            font-weight: bold;
            padding: 10px;
        """)

        self.mode_button = QPushButton("Monitoring Mode")
        self.monitoring_mode = False
        self.mode_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mode_button.setStyleSheet("""
            QPushButton {
                background-color: #2563EB;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 16px;
                font-size: 13px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #1D4ED8;
            }
        """)

        header_layout.addWidget(title, 1)
        header_layout.addWidget(self.mode_button)

        main_layout.addLayout(header_layout)
        self.mode_button.clicked.connect(self.toggle_display_mode)
        #  CONTENT 
        content_layout = QHBoxLayout()
        content_layout.setSpacing(15)

        #  CAMERA PANEL 
        camera_frame = QFrame()
        camera_frame.setStyleSheet("""
            QFrame {
                background-color: #1E293B;
                border-radius: 12px;
            }
        """)

        camera_layout = QVBoxLayout(camera_frame)
        camera_layout.setContentsMargins(15, 15, 15, 15)
        camera_layout.setSpacing(12)

        camera_title = QLabel("LIVE CAMERA")
        camera_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        camera_title.setStyleSheet("""
            color: white;
            font-size: 18px;
            font-weight: bold;
        """)

        self.camera_view = QLabel("CAMERA INITIALIZING...")
        self.camera_view.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.camera_view.setMinimumSize(600, 400)
        self.camera_view.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        self.camera_view.setStyleSheet("""
            background-color: #E2E8F0;
            color: #334155;
            font-size: 20px;
            border-radius: 8px;
        """)

        camera_layout.addWidget(camera_title, 0)
        camera_layout.addWidget(self.camera_view, 1)

        #  STATUS PANEL 
        status_frame = QFrame()
        self.status_frame = status_frame
        status_frame.setMinimumWidth(260)
        status_frame.setMaximumWidth(320)

        status_frame.setStyleSheet("""
            QFrame {
                background-color: #F1F5F9;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
            }""")

        status_layout = QVBoxLayout(status_frame)
        status_layout.setContentsMargins(20, 20, 20, 20)
        status_layout.setSpacing(20)

        self.status_title = QLabel("DRIVER STATUS")
        self.status_title.setStyleSheet("""
            color: blue;
            font-size: 18px;
            font-weight: bold;
        """)

        self.normal_status = QLabel("● NORMAL")
        self.sleepy_status = QLabel("● DROWSINESS")
        self.distracted_status = QLabel("● DISTRACTION")
        #  DANGER / Warning
        self.alert_message_label = QLabel("")
        self.alert_message_label.setWordWrap(True)
        self.alert_message_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.alert_message_label.setVisible(False)

        self.alert_message_label.setMinimumWidth(550)
        self.alert_message_label.setMaximumWidth(750)

        self.alert_message_label.setStyleSheet("""
            QLabel {
                background-color: #FEE2E2;
                color: #DC2626;
                border: 2px solid #EF4444;
                border-radius: 12px;
                padding: 22px;
                font-size: 22px;
                font-weight: bold;
            }
        """)

        self.iam_ok_button = QPushButton("I'M OK")
        self.iam_ok_button.setVisible(False)
        self.iam_ok_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.iam_ok_button.clicked.connect(
            self.acknowledge_danger
        )

        self.iam_ok_button.setStyleSheet("""
            QPushButton {
                background-color: green;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px;
                font-size: 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #15803D;
            }
        """)
        for label in [
            self.normal_status,
            self.sleepy_status,
            self.distracted_status
        ]:
            label.setStyleSheet("""
                color: #CBD5E1;
                font-size: 16px;
                padding: 12px;
            """)

        date_time_title = QLabel("DATE & TIME")
        date_time_title.setStyleSheet("""
            color: #2563EB;
            font-size: 15px;
            font-weight: bold;
        """)

        self.clock_label.setMinimumWidth(0)
        self.clock_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clock_label.setStyleSheet("""
            QLabel {
                color: #1E293B;
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 10px;
                font-size: 17px;
                font-weight: bold;
            }
        """)

        session_title = QLabel("SESSION DURATION")
        session_title.setStyleSheet("""
            color: #2563EB;
            font-size: 15px;
            font-weight: bold;
        """)

        self.session_label.setMinimumWidth(0)
        self.session_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.session_label.setStyleSheet("""
            QLabel {
                color: #1E293B;
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 10px;
                font-size: 15px;
                font-weight: bold;
            }
        """)

        status_layout.addWidget(date_time_title)
        status_layout.addWidget(self.clock_label)
        status_layout.addWidget(session_title)
        status_layout.addWidget(self.session_label)

        status_layout.addWidget(self.status_title)
        status_layout.addWidget(self.normal_status)
        status_layout.addWidget(self.sleepy_status)
        status_layout.addWidget(self.distracted_status)
        # SYSTEM METRICS 
        metrics_title = QLabel("SYSTEM METRICS")
        metrics_title.setStyleSheet("""
            color: #2563EB;
            font-size: 16px;
            font-weight: bold;
            padding-top: 15px;
        """)

        self.ear_label = QLabel("EAR: --")
        self.mar_label = QLabel("MAR: --")
        self.detection_label = QLabel("YOLO DETECTIONS: 0")
        self.fps_label = QLabel("FPS: --")
        self.camera_status_label = QLabel("CAMERA: CONNECTED")
        self.alert_status_label = QLabel("ALERT: INACTIVE")

        for label in [
            self.ear_label,
            self.mar_label,
            self.detection_label,
            self.fps_label,
            self.camera_status_label,
            self.alert_status_label
        ]:
            label.setStyleSheet("""
                color: #334155;
                font-size: 14px;
                padding: 6px;
            """)

        status_layout.addWidget(metrics_title)
        status_layout.addWidget(self.ear_label)
        status_layout.addWidget(self.mar_label)
        status_layout.addWidget(self.detection_label)
        status_layout.addWidget(self.fps_label)
        status_layout.addWidget(self.camera_status_label)
        status_layout.addWidget(self.alert_status_label)
        status_layout.addStretch()

        # Add both panels horizontally
        content_layout.addWidget(camera_frame, 1)
        content_layout.addWidget(status_frame, 0)

        main_layout.addLayout(content_layout, 1)
        main_layout.addWidget(
            self.alert_message_label,
            0,
            Qt.AlignmentFlag.AlignCenter
        )

        main_layout.addWidget(
            self.iam_ok_button,
            0,
            Qt.AlignmentFlag.AlignCenter
        )
        #  FOOTER 
        self.footer = QLabel(
            "SYSTEM READY | CAMERA CONNECTING..."
        )

        self.footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.footer.setStyleSheet("""
            color: #64748B;
            font-size: 13px;
            padding: 8px;
        """)

        main_layout.addWidget(self.footer, 0)

        #  WINDOW STYLE 
        self.setStyleSheet("""
            QMainWindow {
                background-color: #101827;
            }
        """)

        #  CAMERA TIMER 
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_camera)
        self.timer.start(30)

    #  UPDATE CAMERA 
    
    def update_driver_status(self, detections, ear, is_yawning, face_detected):

        detected_classes = {
            item["class_id"] for item in detections
        }

        print("Detected classes:", detected_classes)
        current_time = time.monotonic()

        driver_visible = face_detected and ear is not None

        if not driver_visible:
            if self.no_driver_start_time is None:
                self.no_driver_start_time = current_time

            elapsed_no_driver = current_time - self.no_driver_start_time

            if elapsed_no_driver >= 2.0:
                self.no_driver_active = True

        else:
            self.no_driver_start_time = None
            self.no_driver_active = False
        #  DETECTION LOGIC 

        # YOLO: nhận diện mất tập trung
        is_distracted = bool(
            detected_classes & {1, 2, 3, 4, 5, 6, 7}
        )

        is_safe = 0 in detected_classes

        #  MEDIAPIPE: DROWSINESS 

        is_drowsy = False

        if ear is not None:

            if ear <= self.ear_threshold:

                if self.eye_closed_start_time is None:
                    self.eye_closed_start_time = time.monotonic()

                elapsed = (
                    time.monotonic() - self.eye_closed_start_time
                )

                is_drowsy = elapsed >= self.eye_closed_duration

            else:
                self.eye_closed_start_time = None

        else:
            self.eye_closed_start_time = None

        #  DROWSINESS STATUS 

        if is_drowsy:
            sleepy_text = "● DROWSINESS - DETECTED"
            sleepy_color = "#EF4444"

        elif is_yawning:
            sleepy_text = "● DROWSINESS - YAWNING"
            sleepy_color = "#F59E0B"

        else:
            sleepy_text = "● DROWSINESS - CLEAR"
            sleepy_color = "#CBD5E1"

        self.sleepy_status.setText(sleepy_text)
        self.sleepy_status.setStyleSheet(
            f"color: {sleepy_color}; font-size: 16px; padding: 12px;"
        )

        #  DISTRACTION STATUS 

        if is_distracted:
            self.distracted_status.setText(
                "● DISTRACTION - DETECTED"
            )
            self.distracted_status.setStyleSheet(
                "color: #F59E0B; font-size: 16px; padding: 12px;"
            )
        else:
            self.distracted_status.setText(
                "● DISTRACTION - CLEAR"
            )
            self.distracted_status.setStyleSheet(
                "color: #CBD5E1; font-size: 16px; padding: 12px;"
            )

        #  OVERALL STATUS 

        if self.no_driver_active:
            self.normal_status.setText("● NO DRIVER DETECTED")
            self.normal_status.setStyleSheet(
                "color: #EF4444; font-size: 16px; padding: 12px;"
            )

        elif is_drowsy or is_yawning or is_distracted:
            self.normal_status.setText("● ABNORMAL")
            self.normal_status.setStyleSheet(
                "color: #EF4444; font-size: 16px; padding: 12px;"
            )

        elif is_safe:
            self.normal_status.setText("● NORMAL")
            self.normal_status.setStyleSheet(
                "color: #22C55E; font-size: 16px; padding: 12px;"
            )

        else:
            self.normal_status.setText("● NO CLASSIFICATION")
            self.normal_status.setStyleSheet(
                "color: #94A3B8; font-size: 16px; padding: 12px;"
            )

        # ALERT 

        is_abnormal = is_drowsy or is_yawning or is_distracted  
        if is_drowsy:
            warning_reason = "DROWSINESS DETECTED"
        elif is_yawning:
            warning_reason = "YAWNING DETECTED"
        elif is_distracted:
            warning_reason = "DISTRACTION DETECTED"
        else:
            warning_reason = ""

        # Ghi nhận các loại WARNING vào Database
        active_warning_types = set()

        if is_drowsy:
            active_warning_types.add("Eye Closure")

        if is_yawning:
            active_warning_types.add("Yawning")

        yolo_warning_types = {
            1: "Texting",
            2: "Talking on Phone",
            3: "Operating Radio",
            4: "Drinking",
            5: "Reaching Behind",
            6: "Hair and Makeup",
            7: "Talking to Passenger"
        }

        for class_id in detected_classes:
            if class_id in yolo_warning_types:
                active_warning_types.add(
                    yolo_warning_types[class_id]
                )

        self.update_warning_events(active_warning_types)

        self.update_alert(
            is_abnormal,
            warning_reason,
            self.no_driver_active
        )
    def update_alert(self, is_abnormal, warning_reason="", no_driver=False):

        current_time = time.monotonic()

        if is_abnormal and not self.alert_active:
            self.alert_active = True
            self.alert_start_time = current_time
            self.alert_times.append(current_time)

        elif not is_abnormal and self.alert_active:
            self.alert_active = False
            self.alert_start_time = None

        self.alert_times = [
            t for t in self.alert_times
            if current_time - t <= 60
        ]

        continuous_warning = (
            self.alert_active
            and self.alert_start_time is not None
            and current_time - self.alert_start_time >= 4
        )

        repeated_warning = len(self.alert_times) >= 5

        danger_condition = continuous_warning or repeated_warning

        if danger_condition:
            self.danger_latched = True

        if (
            self.danger_latched
            and self.danger_acknowledged
            and not danger_condition
            and not is_abnormal
        ):
            self.danger_latched = False
            self.danger_acknowledged = False

        # NO DRIVER

        if no_driver:
            print("NO DRIVER ALERT BRANCH ACTIVATED")

            self.alert_sound.stop()
            self.warning_sound_active = False

            if not self.danger_active:
                self.danger_sound.play(loops=-1)
                print("DANGER SOUND PLAY CALLED")
                self.danger_active = True

            if self.active_no_driver_alert_id is None:
                print("STARTING NO DRIVER DATABASE EVENT")

                self.active_no_driver_alert_id = self.db.start_alert(
                    self.session_id,
                    "DANGER",
                    "No Driver Detected",
                    "No face or valid eye data detected for more than 2 seconds"
                )

            self.alert_message_label.setText(
                "NO DRIVER DETECTED\n\n"
                "The driver is not detected by the camera.\n"
                "Please return to the driving position."
            )

            self.alert_message_label.setVisible(True)
            self.iam_ok_button.setVisible(False)
            return

        # DRIVER RETURNS

        if self.active_no_driver_alert_id is not None:
            self.db.end_alert(self.active_no_driver_alert_id)
            self.active_no_driver_alert_id = None

            self.danger_sound.stop()
            self.danger_active = False

        # DANGER

        if self.danger_latched and not self.danger_acknowledged:

            if not self.danger_active:
                self.alert_sound.stop()
                self.warning_sound_active = False

                self.danger_sound.play(loops=-1)
                self.danger_active = True

                if self.active_danger_alert_id is None:
                    self.active_danger_alert_id = self.db.start_alert(
                        self.session_id,
                        "DANGER",
                        "Drowsiness" if continuous_warning else "Repeated Alerts",
                        "Continuous abnormal behavior"
                        if continuous_warning
                        else "5 or more warnings within 60 seconds"
                    )

            self.alert_message_label.setText(
                "DANGER - PLEASE TAKE A REST\n\n"
                "You have received repeated warnings or your "
                "abnormal behavior has lasted too long.\n"
                "Please stop at a safe place and take a rest."
            )

            self.alert_message_label.setVisible(True)
            self.iam_ok_button.setVisible(True)

        # WARNING

        elif is_abnormal and (
            not self.danger_acknowledged or self.danger_latched
        ):

            if self.danger_active:
                self.danger_sound.stop()
                self.danger_active = False

            if not self.warning_sound_active:
                self.alert_sound.play(loops=-1)
                self.warning_sound_active = True

            self.alert_message_label.setText(
                f"WARNING - {warning_reason}\n\n"
                "Please pay attention and focus on the road."
            )

            self.alert_message_label.setVisible(True)
            self.iam_ok_button.setVisible(False)

        # NORMAL / ACKNOWLEDGED

        else:
            self.alert_sound.stop()
            self.danger_sound.stop()

            self.warning_sound_active = False
            self.danger_active = False

            self.alert_message_label.setVisible(False)
            self.iam_ok_button.setVisible(False)
    def acknowledge_danger(self):
        self.alert_sound.stop()
        self.danger_sound.stop()

        self.warning_sound_active = False
        self.danger_active = False

        if self.active_danger_alert_id is not None:
            self.db.end_alert(self.active_danger_alert_id)
            self.active_danger_alert_id = None

            self.danger_acknowledged = True

            self.alert_message_label.clear()
            self.alert_message_label.setVisible(False)
            self.iam_ok_button.setVisible(False)
    def toggle_display_mode(self):
        self.monitoring_mode = not self.monitoring_mode
    
        if self.monitoring_mode:
            self.mode_button.setText("Normal Mode")
        else:
            self.mode_button.setText("Monitoring Mode")
    def update_camera(self):

        frame = self.camera.read_frame()
        current_time = time.perf_counter()
        delta_time = current_time - self.prev_frame_time

        if delta_time > 0:
            self.fps = 1 / delta_time

        self.prev_frame_time = current_time
        if frame is None:
            self.footer.setText(
                "CAMERA ERROR | CHECK CAMERA CONNECTION"
            )
            return
        original_frame = frame.copy()
        #  YOLO DETECTION 

        annotated_frame, detections = self.detector.detect(frame)

        #  MEDIAPIPE DETECTION 

        annotated_frame, ear, mar, is_yawning, face_detected = self.face_mesh.process(annotated_frame)
        print(
            "FACE:", face_detected,
            "| EAR:", ear,
            "| NO DRIVER:", self.no_driver_active
        )
        #  UPDATE DRIVER STATUS 

        self.update_driver_status(detections, ear, is_yawning, face_detected)
        self.mar_label.setText(
            f"MAR: {mar:.3f}" if mar is not None else "MAR: --"
        )
        #  UPDATE SYSTEM METRICS 
        self.fps_label.setText(
        f"FPS: {self.fps:.1f}"
        )
        self.ear_label.setText(
            f"EAR: {ear:.3f}" if ear is not None else "EAR: --"
        )

        self.detection_label.setText(
            f"YOLO DETECTIONS: {len(detections)}"
        )

        #  DISPLAY CAMERA 

        if self.monitoring_mode:
            display_frame = original_frame
        else:
            display_frame = annotated_frame

        frame_rgb = cv2.cvtColor(
            display_frame,
            cv2.COLOR_BGR2RGB
        )
        height, width, channel = frame_rgb.shape
        bytes_per_line = channel * width

        image = QImage(
            frame_rgb.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888
        )

        pixmap = QPixmap.fromImage(image)

        self.camera_view.setPixmap(
            pixmap.scaled(
                self.camera_view.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

        self.footer.setText(
            f"CAMERA CONNECTED | DETECTIONS: {len(detections)}"
        )
    def update_clock(self):
        current_datetime = QDateTime.currentDateTime()

        date_text = current_datetime.toString("dd/MM/yyyy")
        time_text = current_datetime.toString("HH:mm:ss")

        self.clock_label.setText(
            f"{time_text}\n{date_text}"
        )

        elapsed_seconds = int(
            time.monotonic() - self.session_start_time
        )

        hours = elapsed_seconds // 3600
        minutes = (elapsed_seconds % 3600) // 60
        seconds = elapsed_seconds % 60

        self.session_label.setText(
            f"Session: {hours:02d}:{minutes:02d}:{seconds:02d}"
        )
    
    def update_warning_events(self, active_warning_types):
        current_types = set(active_warning_types)
        previous_types = set(self.active_warning_alerts.keys())

        # Kết thúc các WARNING không còn xuất hiện
        ended_types = previous_types - current_types

        for warning_type in ended_types:
            alert_id = self.active_warning_alerts.pop(warning_type)
            self.db.end_alert(alert_id)

        # Tạo bản ghi cho các WARNING mới
        new_types = current_types - previous_types

        for warning_type in new_types:
            alert_id = self.db.start_alert(
                self.session_id,
                "WARNING",
                warning_type,
                f"Detected: {warning_type}"
            )

            self.active_warning_alerts[warning_type] = alert_id

    
    
    def load_sessions(self):
        sessions = self.db.get_sessions()

        self.total_sessions_value.setText(str(len(sessions)))

        total_warnings = sum(
            session["total_warnings"] or 0 for session in sessions
        )
        total_dangers = sum(
            session["total_dangers"] or 0 for session in sessions
        )

        self.total_warnings_value.setText(str(total_warnings))
        self.total_dangers_value.setText(str(total_dangers))

        self.sessions_table.setRowCount(len(sessions))

        for row_index, session in enumerate(sessions):
            values = [
                session["session_id"],
                session["start_time"],
                session["end_time"] or "In Progress",
                f'{session["duration_seconds"] or 0:.0f} sec',
                session["total_warnings"] or 0,
                session["total_dangers"] or 0
            ]

            for column_index, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.sessions_table.setItem(row_index, column_index, item)

    def load_alerts_for_session(self, row, column):
        session_item = self.sessions_table.item(row, 0)

        if session_item is None:
            return

        session_id = int(session_item.text())

        alerts = self.db.get_alerts_for_session(session_id)

        self.alerts_table.setRowCount(len(alerts))

        for row_index, alert in enumerate(alerts):
            duration = alert["duration_seconds"]

            values = [
                alert["alert_level"],
                alert["alert_type"],
                alert["reason"] or "",
                alert["start_time"],
                alert["end_time"] or "In Progress",
                f"{duration or 0:.0f} sec"
            ]

            for column_index, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.alerts_table.setItem(row_index, column_index, item)

    def on_tab_changed(self, index):
        current_tab = self.tabs.tabText(index)

        if current_tab == "Monitoring History":
            self.timer.stop()
            self.clock_timer.stop()
            self.load_sessions()

        elif current_tab == "Live Monitoring":
            self.timer.start()
            self.clock_timer.start()

    def closeEvent(self, event):

        self.timer.stop()
        self.clock_timer.stop()

        self.db.end_session(self.session_id)

        self.camera.release()
        self.face_mesh.close()

        event.accept()


#  RUN APPLICATION 
if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = DriverMonitoringApp()
    window.showMaximized()

    sys.exit(app.exec())
