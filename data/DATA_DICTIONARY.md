# TỪ ĐIỂN DỮ LIỆU (DATA DICTIONARY) — SIGNLEARN AI

Tài liệu mô tả nguồn dữ liệu, cấu trúc thư mục, danh mục 34 ký hiệu Ngôn ngữ Ký hiệu Việt Nam (VSL), định dạng vector đặc trưng AI và các bảng lưu trữ dữ liệu cốt lõi trong hệ thống **SignLearn AI**.

---

## 1. Nguồn dữ liệu & Quy tắc tổ chức

Hệ thống sử dụng hai nguồn dữ liệu video kết hợp để phục vụ đồng thời việc hiển thị bài học trực quan và huấn luyện mô hình nhận diện AI:

1. **Bộ video từ điển chuẩn VSL (34 video gốc):**
   * **Mục đích:** Hiển thị minh họa trong Thư viện Bài học và cung cấp lượt mẫu landmarks chuẩn ban đầu.
   * **Nguồn tham khảo:** Hệ thống Từ điển Ngôn ngữ Ký hiệu Việt Nam (QIPEDC).
   * **Vị trí lưu trữ:**
     * `data/videos/static/`: 20 video chuẩn thuộc nhóm ký hiệu tĩnh.
     * `data/videos/dynamic/`: 14 video chuẩn thuộc nhóm ký hiệu động.
2. **Bộ video mẫu tự quay bổ sung (Datasets nhóm thực hiện):**
   * **Mục đích:** Tăng số lượng mẫu độc lập, đa dạng hóa người thực hiện, góc quay và điều kiện ánh sáng nhằm hạn chế overfitting khi huấn luyện AI (không hiển thị trong giao diện bài học).
   * **Quy trình xử lý:** Quay mẫu theo từng ký hiệu $\rightarrow$ lọc bỏ clip mờ/mất bàn tay $\rightarrow$ chuẩn hóa tên file và gom vào thư mục theo mã ký hiệu (`<MÃ_KÝ_HIỆU>`).
   * **Vị trí lưu trữ cục bộ:**
     * `data/datasets/static/<MÃ_KÝ_HIỆU>/*.mp4`
     * `data/datasets/dynamic/<MÃ_KÝ_HIỆU>/*.mp4`
   * **Link lưu trữ bộ dữ liệu gốc (Google Drive):** `https://drive.google.com/drive/folders/1yX1_dWqvsfVpBo1xTaqQ7sMHFdDHqF7X?usp=sharing`

### Định dạng tệp hỗ trợ
* **Video:** `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`
* **Hình ảnh minh họa / mẫu tĩnh:** `.png`, `.jpg`, `.jpeg`, `.webp`

---

## 2. Cấu trúc thư mục dữ liệu & tài nguyên

```text
├── data/
│   ├── DATA_DICTIONARY.md          # Tài liệu mô tả dữ liệu (tệp này)
│   ├── videos/                     # 34 video chuẩn gắn vào bài học
│   │   ├── static/                 # 20 ký hiệu tĩnh
│   │   └── dynamic/                # 14 ký hiệu động
│   ├── datasets/                   # Video nhóm tự quay bổ sung mẫu huấn luyện AI
│   │   ├── static/<SIGN_CODE>/
│   │   └── dynamic/<SIGN_CODE>/
│   ├── raw/                        # Thư mục dữ liệu thô trung gian
│   └── processed/                  # Thư mục dữ liệu đã xử lý
├── assets/
│   ├── videos/                     # Video quản trị viên tải lên qua giao diện
│   └── images/                     # Hình ảnh minh họa bài học
├── database/
│   └── signlearn_ai.db             # CSDL SQLite (16 bảng quản lý bằng SQLAlchemy)
└── models/
    └── checkpoints/                # Các phiên bản mô hình AI (.joblib)
```

---

## 3. Danh mục 34 ký hiệu chuẩn (VSL_DEFAULT_META)

Hệ thống quản lý **34 ký hiệu** thuộc **3 danh mục** (`Nguyên âm`, `Phụ âm`, `Dấu thanh`) và **4 cấp độ** (`Cơ bản`, `Sơ cấp`, `Trung cấp`, `Nâng cao`). Phân loại `static` (20 lớp) hoặc `dynamic` (14 lớp) được gán tự động theo thư mục chứa video khi thực hiện Import.

| STT | Mã ký hiệu (`sign_code`) | Tên hiển thị (`name`) | Danh mục | Cấp độ | Mô tả động tác chuẩn |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `A` | Chữ A | Nguyên âm | Cơ bản | Nắm bốn ngón tay lại, ngón cái áp sát bên cạnh ngón trỏ. |
| 2 | `AW` | Chữ Ă | Nguyên âm | Sơ cấp | Thực hiện hình chữ A kết hợp nét dấu mũ ngửa theo chuẩn VSL. |
| 3 | `AA` | Chữ Â | Nguyên âm | Sơ cấp | Thực hiện hình chữ A kết hợp nét dấu mũ úp theo chuẩn VSL. |
| 4 | `B` | Chữ B | Phụ âm | Cơ bản | Duỗi thẳng bốn ngón khép sát nhau, gập ngón cái vào lòng bàn tay. |
| 5 | `C` | Chữ C | Phụ âm | Cơ bản | Cong cả bàn tay và ngón cái tạo thành hình chữ C. |
| 6 | `D` | Chữ D | Phụ âm | Cơ bản | Giơ thẳng ngón trỏ, các ngón còn lại chụm đầu vào ngón cái. |
| 7 | `DD` | Chữ Đ | Phụ âm | Sơ cấp | Thực hiện hình chữ D kết hợp nét ngang theo chuẩn VSL. |
| 8 | `E` | Chữ E | Nguyên âm | Cơ bản | Gập bốn ngón tay xuống chạm nhẹ lên ngón cái đang gập ngang. |
| 9 | `EE` | Chữ Ê | Nguyên âm | Sơ cấp | Thực hiện hình chữ E kết hợp dấu mũ theo chuẩn VSL. |
| 10 | `G` | Chữ G | Phụ âm | Sơ cấp | Duỗi ngang ngón trỏ và ngón cái song song nhau. |
| 11 | `H` | Chữ H | Phụ âm | Cơ bản | Duỗi ngang ngón trỏ và ngón giữa khép sát nhau. |
| 12 | `I` | Chữ I | Nguyên âm | Cơ bản | Giơ thẳng ngón út lên trên, các ngón còn lại nắm gọn. |
| 13 | `K` | Chữ K | Phụ âm | Sơ cấp | Giơ ngón trỏ và ngón giữa hình chữ V, đặt đầu ngón cái vào giữa. |
| 14 | `L` | Chữ L | Phụ âm | Cơ bản | Duỗi ngón trỏ hướng lên và ngón cái hướng ngang tạo góc vuông. |
| 15 | `M` | Chữ M | Phụ âm | Trung cấp | Gập ba ngón trỏ, giữa, áp út phủ lên trên ngón cái. |
| 16 | `N` | Chữ N | Phụ âm | Trung cấp | Gập hai ngón trỏ và giữa phủ lên trên ngón cái. |
| 17 | `O` | Chữ O | Nguyên âm | Cơ bản | Chụm đầu tất cả các ngón tay lại tạo thành vòng tròn chữ O. |
| 18 | `OO` | Chữ Ô | Nguyên âm | Sơ cấp | Thực hiện hình chữ O kết hợp dấu mũ theo chuẩn VSL. |
| 19 | `OW` | Chữ Ơ | Nguyên âm | Sơ cấp | Thực hiện hình chữ O kết hợp móc râu theo chuẩn VSL. |
| 20 | `P` | Chữ P | Phụ âm | Sơ cấp | Giống hình chữ K nhưng chúc bàn tay hướng xuống dưới, phẩy nhẹ tay một cái. |
| 21 | `Q` | Chữ Q | Phụ âm | Sơ cấp | Giống hình chữ G nhưng chúc đầu ngón trỏ và cái xuống dưới, hất nhẹ tay từ trong ra trước. |
| 22 | `R` | Chữ R | Phụ âm | Sơ cấp | Bắt chéo ngón giữa lên phía sau ngón trỏ đang giơ thẳng, hất nhẹ tay từ trong ra trước. |
| 23 | `S` | Chữ S | Phụ âm | Cơ bản | Nắm chặt bốn ngón tay, vắt ngón cái ngang phía trước. |
| 24 | `T` | Chữ T | Phụ âm | Trung cấp | Gập ngón trỏ phủ qua đầu ngón cái đang kẹp giữa trỏ và giữa. |
| 25 | `U` | Chữ U | Nguyên âm | Cơ bản | Giơ thẳng ngón trỏ và ngón giữa khép sát nhau hướng lên. |
| 26 | `UW` | Chữ Ư | Nguyên âm | Sơ cấp | Thực hiện hình chữ U kết hợp móc râu theo chuẩn VSL. |
| 27 | `V` | Chữ V | Phụ âm | Cơ bản | Giơ thẳng ngón trỏ và ngón giữa tách rộng tạo hình chữ V. |
| 28 | `X` | Chữ X | Phụ âm | Sơ cấp | Giơ ngón trỏ hơi cong hình móc câu, các ngón khác nắm lại. |
| 29 | `Y` | Chữ Y | Nguyên âm | Cơ bản | Duỗi thẳng ngón cái và ngón út, gập ba ngón giữa. |
| 30 | `DAU_SAC` | Dấu Sắc | Dấu thanh | Sơ cấp | Giơ ngón trỏ, đưa nét xiên từ trên phải xuống dưới trái. |
| 31 | `DAU_HUYEN` | Dấu Huyền | Dấu thanh | Sơ cấp | Giơ ngón trỏ, đưa nét xiên từ trên trái xuống dưới phải. |
| 32 | `DAU_HOI` | Dấu Hỏi | Dấu thanh | Trung cấp | Giơ ngón trỏ, vẽ đường cong hình móc dấu hỏi trên không. |
| 33 | `DAU_NGA` | Dấu Ngã | Dấu thanh | Trung cấp | Giơ ngón trỏ, vẽ đường lượn sóng hình dấu ngã. |
| 34 | `DAU_NANG` | Dấu Nặng | Dấu thanh | Cơ bản | Giơ ngón trỏ, chấm dứt khoát một điểm xuống phía trước. |

---

## 4. Đặc tả đặc trưng AI (Feature Schema)

Tất cả video/ảnh đầu vào đều đi qua **MediaPipe Hands** để trích xuất tọa độ 3D của 21 điểm khớp bàn tay (`x, y, z`).

### 4.1. Đặc trưng Ký hiệu Tĩnh (`static`) — 63 chiều (`float32`)
* **Lấy mẫu khung hình:** Lấy tối đa `40` khung hình rải đều trong đoạn giữa video (từ `15%` đến `85%` thời lượng clip) để tránh động tác đưa tay vào/rút tay ra.
* **Chuẩn hóa:** Dời gốc tọa độ về cổ tay (khớp `#0`) và chia cho khoảng cách lớn nhất từ cổ tay đến các khớp còn lại (`max_dist`), tạo ra vector `21 × 3 = 63` chiều bất biến theo vị trí và khoảng cách camera.

### 4.2. Đặc trưng Ký hiệu Động (`dynamic`) — 293 chiều (`float32`)
* **Cắt pha chuyển động (`trim_active_motion`):** Tự động loại bỏ đoạn tay đứng yên ở đầu/cuối clip dựa trên vận tốc trung bình của 6 khớp chính (cổ tay `#0` và 5 đầu ngón `#4, #8, #12, #16, #20`) chuẩn hóa theo kích thước bàn tay (`hand_scale`).
* **Cấu trúc vector 293 chiều:**

| Thành phần | Số chiều | Chi tiết tính toán |
| :--- | :-: | :--- |
| Dáng tay tại 3 mốc thời gian | `189` (`63 × 3`) | Trung bình dáng tay chuẩn hóa quanh mốc Đầu (`15%`), Giữa (`50%`) và Cuối (`85%`) của pha chuyển động. |
| Quỹ đạo Cổ tay (`#0`) | `48` (`24 × 2`) | Nội suy tuyến tính chuỗi tọa độ 2D `(x, y)` về `24` bước, trừ vị trí đầu và chuẩn hóa với ngưỡng sàn `0.5 × hand_scale`. |
| Quỹ đạo Đầu ngón trỏ (`#8`) | `48` (`24 × 2`) | Nội suy tuyến tính chuỗi tọa độ 2D `(x, y)` về `24` bước, dùng chung mẫu số chuẩn hóa để chống phóng đại nhiễu rung tay. |
| Đặc trưng động học tổng hợp | `8` | Dịch chuyển ròng cổ tay `(dx, dy)`, dịch chuyển ròng ngón trỏ `(dx, dy)`, tổng độ dài đường đi cổ tay & ngón trỏ, tỷ lệ biên độ ngón trỏ trên `hand_scale`, và tỷ lệ lệch biên độ ngang/dọc (`hv_ratio`). |

---

## 5. Quy trình làm sạch & Phân chia tập dữ liệu huấn luyện

Trước khi đưa vào huấn luyện mô hình (Ensemble: SVM RBF + MLP + Random Forest), dữ liệu trong bảng `sign_samples` đi qua các bước kiểm soát tự động:

* **Lọc mẫu lỗi (`removed_invalid`):** Loại bỏ mẫu có số chiều sai lệch (khác `63` hoặc `293`) hoặc chứa giá trị không hữu hạn (`NaN`, `Inf`).
* **Khử trùng lặp (`removed_duplicates`):** Làm tròn đặc trưng đến 4 chữ số thập phân và loại bỏ các vector trùng lặp trên cùng một nhãn.
* **Điều kiện tối thiểu:** Cần ít nhất `2` lớp và tối thiểu `3` mẫu độc lập mỗi lớp.
* **Phân chia tập dữ liệu:** Tách phân tầng (`stratify`) theo tỷ lệ **64% Train / 16% Validation / 20% Test**.
* **Tăng cường dữ liệu (Data Augmentation):** Co giãn nhẹ tỷ lệ `0.95–1.05` kết hợp nhiễu Gaussian (`std = 0.018`, `2` bản sao cho Static và `4` bản sao cho Dynamic) — **chỉ thực hiện trên tập Train**, tuyệt đối không tác động lên tập Validation và Test.

---

## 6. Mô tả các trường dữ liệu cốt lõi trong CSDL (`signlearn_ai.db`)

CSDL gồm **16 bảng** quan hệ (SQLite + SQLAlchemy). Dưới đây là các trường chính thuộc nhóm bảng dữ liệu AI và người dùng:

| Bảng | Trường chính | Kiểu dữ liệu / Mô tả |
| :--- | :--- | :--- |
| `users` | `id`, `role_id`, `username`, `email`, `password_hash`, `full_name`, `is_active`, `is_deleted` | Lưu thông tin tài khoản, mật khẩu băm bằng `bcrypt` và trạng thái xóa mềm. |
| `signs` | `id`, `sign_code`, `name`, `sign_type`, `description`, `is_deleted` | Danh mục ký hiệu (`static` / `dynamic`) liên kết với bài học và mẫu AI. |
| `sign_samples` | `id`, `sign_id`, `sample_type`, `features_json`, `is_valid`, `source` | Lưu vector đặc trưng dạng JSON (`63` hoặc `293` phần tử) kèm nhãn nguồn (`dataset:...`, `upload_vid:...`, `upload_img:...`, `admin_camera`). |
| `ai_models` | `id`, `version_name`, `model_type`, `algorithm`, `file_path`, `classes_json`, `accuracy`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix_json`, `sample_count`, `is_active` | Quản lý phiên bản mô hình `.joblib`, chỉ số đánh giá trên tập Test và cờ kích hoạt (`is_active`). |
| `model_training_history` | `ai_model_id`, `model_type`, `algorithm`, `total_samples`, `train_samples`, `val_samples`, `test_samples`, `removed_invalid`, `removed_duplicates`, `status`, `notes`, `trained_by`, `created_at` | Nhật ký kiểm toán đầy đủ cho từng lần huấn luyện và làm sạch dữ liệu. |