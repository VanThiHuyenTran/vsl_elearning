# SignLearn AI — Ứng dụng Web Học & Nhận Diện Ngôn Ngữ Ký Hiệu Việt Nam (VSL)

Ứng dụng web tương tác hỗ trợ học tập, luyện tập và kiểm tra Ngôn ngữ Ký hiệu Việt Nam (34 ký hiệu gồm 19 chữ cái tĩnh và 15 ký hiệu động) tích hợp trí tuệ nhân tạo thời gian thực, cơ sở dữ liệu quan hệ 16 bảng và bảng phân tích tiến độ học tập.

- **Link triển khai trực tuyến:** `https://vanthihuyentran-ranglearn-vsl-elearning.streamlit.app/`
- **Link bộ dữ liệu video tự thu (Google Drive):** `https://drive.google.com/drive/folders/1yX1_dWqvsfVpBo1xTaqQ7sMHFdDHqF7X?usp=sharing`
- **Tài khoản demo Quản trị viên:** `admin` / `Admin@123`
- **Tài khoản demo Học viên:** `tạo ở mục đăng ký`

---

## 1. Kiến trúc luồng xử lý dữ liệu

Dự án được thiết kế khép kín theo 7 giai đoạn:

`Nguồn dữ liệu (Video từ điển VSL + Video nhóm quay)`
$\rightarrow$ `Thu thập (Quét thư mục & trích xuất 21 khớp bàn tay qua MediaPipe)`
$\rightarrow$ `Làm sạch & Xử lý (Chuẩn hóa cổ tay, cắt frame tĩnh, lọc lỗi/trùng lặp, chuẩn hóa thang đo)`
$\rightarrow$ `Cơ sở dữ liệu (SQLite + SQLAlchemy ORM — 16 bảng chuẩn hóa)`
$\rightarrow$ `Phân tích (Huấn luyện AI Static 63D / Dynamic 293D & thống kê tiến độ học tập)`
$\rightarrow$ `Trực quan hóa (Plotly Dashboard Học viên/Admin & Confusion Matrix)`
$\rightarrow$ `Ứng dụng Streamlit (5 trang tương tác + Camera WebRTC thời gian thực)`

---

## 2. Công nghệ sử dụng

- **Giao diện & Web App:** Streamlit, `streamlit-webrtc`
- **Thị giác máy tính & Học máy:** MediaPipe (`0.10.21`), OpenCV, NumPy, Pandas, Scikit-learn (`RandomForest`, `SVM`, `MLP`, `Ensemble`), Joblib
- **Cơ sở dữ liệu & Bảo mật:** SQLite, SQLAlchemy ORM, `bcrypt`
- **Trực quan hóa:** Plotly

---

## 3. Cấu trúc thư mục dự án

```text
vsl_elearning/
├── app.py                      # Trang chủ & tổng quan hệ thống
├── config.py                   # Cấu hình đường dẫn, siêu tham số, metadata 34 ký hiệu
├── pages/
│   ├── 1_Hoc_Ky_Hieu.py        # Học ký hiệu (tìm kiếm, lọc, xem video H.264, tiến độ)
│   ├── 2_Kiem_Tra_Camera.py    # Thực hành & Kiểm tra qua Camera (4 chế độ)
│   ├── 3_Phan_Tich_Du_Lieu.py  # Thống kê, KPI và biểu đồ Học viên / Admin
│   └── 4_Quan_Ly_Bai_Hoc.py    # Quản trị CRUD, nạp dataset & huấn luyện/quản lý phiên bản AI
├── src/
│   ├── db.py                   # Kết nối SQLite & khởi tạo phiên làm việc
│   ├── models.py               # Định nghĩa 16 bảng ORM (SQLAlchemy)
│   ├── auth_service.py         # Đăng ký, đăng nhập, mã hóa bcrypt & phân quyền
│   ├── services.py             # Nghiệp vụ CRUD, tìm kiếm, chấm điểm & thống kê
│   ├── ai_core.py              # Trích xuất đặc trưng 63D/293D, làm sạch, train & dự đoán
│   └── ui_nav.py               # Thanh điều hướng đa trang
├── data/
│   ├── videos/                 # 34 video từ điển chuẩn H.264 (19 static + 15 dynamic)
│   └── DATA_DICTIONARY.md      # Tài liệu mô tả nguồn dữ liệu và quy trình xử lý
├── database/
│   ├── signlearn_ai.db         # CSDL SQLite đã nạp sẵn bài học & dữ liệu mẫu
│   └── schema.sql              # Cấu trúc SQL của 16 bảng và chỉ mục
├── models/checkpoints/         # File trọng số mô hình AI (.joblib) đã huấn luyện
├── tests/test_system.py        # Bộ kiểm thử tích hợp cơ bản
├── requirements.txt            # Danh sách thư viện Python
└── packages.txt                # Gói hệ thống Linux cho Streamlit Cloud
```
## 4. Hướng dẫn cài đặt và chạy chương trình
Yêu cầu môi trường Python 3.11

# 1. Tải mã nguồn về máy
git clone https://github.com/VanThiHuyenTran/vsl_elearning.git
cd vsl_elearning

# 2. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt thư viện
pip install -r requirements.txt

# 4. Chạy ứng dụng web
streamlit run app.py

