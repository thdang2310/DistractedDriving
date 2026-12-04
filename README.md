# Hệ thống Giám sát Trạng thái Mất Tập trung của Tài xế (Driver Monitoring System)

## 1. Giới thiệu
Hệ thống giám sát trạng thái mất tập trung của tài xế là ứng dụng desktop chạy ngoại tuyến (offline) trên CPU, ứng dụng thị giác máy tính để theo dõi người lái theo thời gian thực qua webcam. Hệ thống hỗ trợ:
- **Nhận diện hành vi mất tập trung:** Sử dụng mô hình YOLOv8n phân loại 8 lớp hành vi lái xe (`c0`–`c7`).
- **Phát hiện buồn ngủ & ngáp:** Trích xuất 478 điểm mốc khuôn mặt bằng MediaPipe Face Mesh, tính toán chỉ số đóng mắt (**EAR ≤ 0,20**) và mở miệng (**MAR ≥ 0,60**) kết hợp bộ lọc thời gian duy trì **1,25 giây** để hạn chế báo động giả khi chớp mắt hoặc nói chuyện.
- **Cảnh báo phân tầng & an toàn:**
  - `WARNING`: Cảnh báo bằng âm thanh khi phát hiện hành vi bất thường hoặc dấu hiệu buồn ngủ.
  - `DANGER`: Báo động liên tục khi vi phạm kéo dài ≥ 4 giây hoặc lặp lại ≥ 5 lần trong 60 giây (kèm nút xác nhận `"I'M OK"`).
  - `NO DRIVER DETECTED`: Tự động kích hoạt báo động `DANGER` khi không phát hiện khuôn mặt / dữ liệu EAR hợp lệ liên tục **≥ 2,0 giây**, và **tự động tắt cảnh báo** ngay khi người lái quay lại khung hình mà không cần bấm nút xác nhận.
- **Lưu trữ & tra cứu lịch sử:** Tự động ghi nhận phiên giám sát và chi tiết sự kiện cảnh báo vào cơ sở dữ liệu cục bộ SQLite, hỗ trợ xem lại trực tiếp trên giao diện `Monitoring History`.

---

## 2. Công nghệ sử dụng
- **Ngôn ngữ lập trình:** Python 3.11+
- **Nhận diện hành vi:** `ultralytics` (YOLOv8n)
- **Phân tích khuôn mặt & sinh lý:** `mediapipe` (Face Mesh – 478 điểm mốc), `opencv-python`
- **Giao diện người dùng (Desktop GUI):** `PySide6`
- **Âm thanh cảnh báo:** `pygame`
- **Cơ sở dữ liệu:** `sqlite3` (tích hợp sẵn trong Python)

---

## 3. Yêu cầu môi trường
- **Hệ điều hành:** Windows 10/11 (64-bit).
- **Phần cứng:** Máy tính cá nhân sử dụng CPU (không bắt buộc GPU rời), tối thiểu 8GB RAM, có gắn webcam (hỗ trợ độ phân giải 1280×720).
- **Python:** Khuyến nghị Python `3.11.x`.

> **Lưu ý quan trọng trên Windows:** Đường dẫn thư mục lưu dự án **không được chứa ký tự tiếng Việt có dấu** để tránh lỗi nạp tài nguyên của thư viện MediaPipe.

---

## 4. Hướng dẫn cài đặt thư viện
```bash
Bước 1 : Tải mã nguồn về máy
Bash
git clone [https://github.com/thdang2310/DistractedDriving.git](https://github.com/thdang2310/DistractedDriving.git)
cd DistractedDriving
Bước 2: Tạo và kích hoạt môi trường ảo Python
Bash
python -m venv .venv
.venv\Scripts\activate
Bước 3: Cài đặt các thư viện phụ thuộc
Bash
pip install -r requirements.txt
5. Hướng dẫn chạy chương trình
Sau khi kích hoạt môi trường ảo và cài đặt đầy đủ thư viện, khởi chạy ứng dụng bằng lệnh:
Bash

python src/main.py
Khi khởi động:

Ứng dụng sẽ tự động kết nối webcam mặc định (chỉ số 0), khởi tạo tệp cơ sở dữ liệu database/monitoring.db (nếu chưa tồn tại) và mở thẻ Live Monitoring.

Chuyển đổi giữa hai chế độ hiển thị (Normal Mode / Monitoring Mode) bằng nút chuyển chế độ trên giao diện.

Chuyển sang thẻ Monitoring History để xem danh sách các phiên giám sát và chi tiết sự kiện cảnh báo đã lưu.

6. Cấu trúc thư mục
Plaintext
DistractedDriving/
├── src/
│   ├── main.py              # Giao diện PySide6, vòng lặp QTimer và logic cảnh báo
│   ├── camera.py            # Kết nối và đọc khung hình từ webcam (OpenCV)
│   ├── detection.py         # Nạp trọng số best.pt và suy luận YOLOv8n
│   ├── face_mesh.py         # Trích xuất 478 điểm mốc, tính EAR/MAR và cờ face_detected
│   └── database.py          # Khởi tạo và thao tác cơ sở dữ liệu SQLite
├── models/
│   └── weights/
│       └── best.pt          # Trọng số mô hình YOLOv8n đã huấn luyện
├── sounds/                  # Các tệp âm thanh cảnh báo WARNING và DANGER
├── database/                # Chứa tệp monitoring.db (tự động tạo khi chạy)
├── requirements.txt         # Danh sách thư viện và phiên bản phụ thuộc
└── README.md                # Tài liệu hướng dẫn dự án
7. Lưu ý về webcam và trọng số best.pt
Webcam: Hệ thống mặc định mở thiết bị camera có chỉ số 0 (cv2.VideoCapture(0)). Nếu máy tính có nhiều camera (ví dụ webcam tích hợp và webcam rời), hãy đảm bảo webcam cần dùng đang hoạt động và không bị ứng dụng khác chiếm dụng, hoặc điều chỉnh tham số camera_index trong src/camera.py.

Trọng số best.pt: Đảm bảo tệp trọng số best.pt nằm đúng đường dẫn models/weights/best.pt trước khi chạy src/main.py. Nếu tệp trọng số chưa được tải về (do giới hạn dung lượng Git), hãy tải tệp best.pt và đặt vào đúng thư mục trên.
