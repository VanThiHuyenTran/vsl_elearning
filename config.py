import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Thư mục dữ liệu, tài nguyên và mô hình
DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "signlearn_ai.db"
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VIDEOS_DIR = DATA_DIR / "videos"

ASSETS_DIR = BASE_DIR / "assets"
ASSETS_VIDEOS_DIR = ASSETS_DIR / "videos"
ASSETS_IMAGES_DIR = ASSETS_DIR / "images"

MODELS_DIR = BASE_DIR / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
REPORTS_DIR = BASE_DIR / "reports"

# Cấu hình AI & nhận diện
CONFIDENCE_THRESHOLD = 0.70
DYNAMIC_SEQ_LEN = 24       # Số bước nội suy quỹ đạo đưa vào mô hình AI
DYNAMIC_PREP_SEC = 1.5     # Đếm ngược chuẩn bị sau khi bấm nút (giây)
DYNAMIC_RECORD_SEC = 3.5   # Thời gian ghi mặc định cho 1 ký hiệu động (giây)
MAX_STATIC_FRAMES_PER_VIDEO = 40

# Tài khoản quản trị mặc định (ưu tiên lấy từ biến môi trường)
DEFAULT_ADMIN_USERNAME = os.getenv("SIGNLEARN_ADMIN_USER", "admin")
DEFAULT_ADMIN_PASSWORD = os.getenv("SIGNLEARN_ADMIN_PASS", "Admin@123")
DEFAULT_ADMIN_EMAIL = os.getenv("SIGNLEARN_ADMIN_EMAIL", "admin@signlearn.local")

LESSON_LEVELS = ["Cơ bản", "Sơ cấp", "Trung cấp", "Nâng cao"]
SIGN_TYPES = ["static", "dynamic"]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# Bảng ánh xạ chuẩn 34 ký hiệu tiếng Việt (hỗ trợ tự động import từ thư mục data/videos)
VSL_DEFAULT_META = {
    "A": ("Chữ A", "Nguyên âm", "Cơ bản", "Nắm bốn ngón tay lại, ngón cái áp sát bên cạnh ngón trỏ."),
    "AW": ("Chữ Ă", "Nguyên âm", "Sơ cấp", "Thực hiện hình chữ A kết hợp nét dấu mũ ngửa theo chuẩn VSL."),
    "AA": ("Chữ Â", "Nguyên âm", "Sơ cấp", "Thực hiện hình chữ A kết hợp nét dấu mũ úp theo chuẩn VSL."),
    "B": ("Chữ B", "Phụ âm", "Cơ bản", "Duỗi thẳng bốn ngón khép sát nhau, gập ngón cái vào lòng bàn tay."),
    "C": ("Chữ C", "Phụ âm", "Cơ bản", "Cong cả bàn tay và ngón cái tạo thành hình chữ C."),
    "D": ("Chữ D", "Phụ âm", "Cơ bản", "Giơ thẳng ngón trỏ, các ngón còn lại chụm đầu vào ngón cái."),
    "DD": ("Chữ Đ", "Phụ âm", "Sơ cấp", "Thực hiện hình chữ D kết hợp nét ngang theo chuẩn VSL."),
    "E": ("Chữ E", "Nguyên âm", "Cơ bản", "Gập bốn ngón tay xuống chạm nhẹ lên ngón cái đang gập ngang."),
    "EE": ("Chữ Ê", "Nguyên âm", "Sơ cấp", "Thực hiện hình chữ E kết hợp dấu mũ theo chuẩn VSL."),
    "G": ("Chữ G", "Phụ âm", "Sơ cấp", "Duỗi ngang ngón trỏ và ngón cái song song nhau."),
    "H": ("Chữ H", "Phụ âm", "Cơ bản", "Duỗi ngang ngón trỏ và ngón giữa khép sát nhau."),
    "I": ("Chữ I", "Nguyên âm", "Cơ bản", "Giơ thẳng ngón út lên trên, các ngón còn lại nắm gọn."),
    "K": ("Chữ K", "Phụ âm", "Sơ cấp", "Giơ ngón trỏ và ngón giữa hình chữ V, đặt đầu ngón cái vào giữa."),
    "L": ("Chữ L", "Phụ âm", "Cơ bản", "Duỗi ngón trỏ hướng lên và ngón cái hướng ngang tạo góc vuông."),
    "M": ("Chữ M", "Phụ âm", "Trung cấp", "Gập ba ngón trỏ, giữa, áp út phủ lên trên ngón cái."),
    "N": ("Chữ N", "Phụ âm", "Trung cấp", "Gập hai ngón trỏ và giữa phủ lên trên ngón cái."),
    "O": ("Chữ O", "Nguyên âm", "Cơ bản", "Chụm đầu tất cả các ngón tay lại tạo thành vòng tròn chữ O."),
    "OO": ("Chữ Ô", "Nguyên âm", "Sơ cấp", "Thực hiện hình chữ O kết hợp dấu mũ theo chuẩn VSL."),
    "OW": ("Chữ Ơ", "Nguyên âm", "Sơ cấp", "Thực hiện hình chữ O kết hợp móc râu theo chuẩn VSL."),
    "P": ("Chữ P", "Phụ âm", "Sơ cấp", "Giống hình chữ K nhưng chúc bàn tay hướng xuống dưới, phẩy nhẹ tay một cái."),
    "Q": ("Chữ Q", "Phụ âm", "Sơ cấp", "Giống hình chữ G nhưng chúc đầu ngón trỏ và cái xuống dưới, hất nhẹ tay từ trong ra trước."),
    "R": ("Chữ R", "Phụ âm", "Sơ cấp", "Bắt chéo ngón giữa lên phía sau ngón trỏ đang giơ thẳng, hất nhẹ tay từ trong ra trước."),
    "S": ("Chữ S", "Phụ âm", "Cơ bản", "Nắm chặt bốn ngón tay, vắt ngón cái ngang phía trước."),
    "T": ("Chữ T", "Phụ âm", "Trung cấp", "Gập ngón trỏ phủ qua đầu ngón cái đang kẹp giữa trỏ và giữa."),
    "U": ("Chữ U", "Nguyên âm", "Cơ bản", "Giơ thẳng ngón trỏ và ngón giữa khép sát nhau hướng lên."),
    "UW": ("Chữ Ư", "Nguyên âm", "Sơ cấp", "Thực hiện hình chữ U kết hợp móc râu theo chuẩn VSL."),
    "V": ("Chữ V", "Phụ âm", "Cơ bản", "Giơ thẳng ngón trỏ và ngón giữa tách rộng tạo hình chữ V."),
    "X": ("Chữ X", "Phụ âm", "Sơ cấp", "Giơ ngón trỏ hơi cong hình móc câu, các ngón khác nắm lại."),
    "Y": ("Chữ Y", "Nguyên âm", "Cơ bản", "Duỗi thẳng ngón cái và ngón út, gập ba ngón giữa."),
    "DAU_SAC": ("Dấu Sắc", "Dấu thanh", "Sơ cấp", "Giơ ngón trỏ, đưa nét xiên từ trên phải xuống dưới trái."),
    "DAU_HUYEN": ("Dấu Huyền", "Dấu thanh", "Sơ cấp", "Giơ ngón trỏ, đưa nét xiên từ trên trái xuống dưới phải."),
    "DAU_HOI": ("Dấu Hỏi", "Dấu thanh", "Trung cấp", "Giơ ngón trỏ, vẽ đường cong hình móc dấu hỏi trên không."),
    "DAU_NGA": ("Dấu Ngã", "Dấu thanh", "Trung cấp", "Giơ ngón trỏ, vẽ đường lượn sóng hình dấu ngã."),
    "DAU_NANG": ("Dấu Nặng", "Dấu thanh", "Cơ bản", "Giơ ngón trỏ, chấm dứt khoát một điểm xuống phía trước."),
}

CUSTOM_CSS = """
<style>
    .stApp { background-color: #FFFFFF; }
    section[data-testid="stSidebar"] { background-color: #F4F6F9; }
    .sl-hero {
        background: linear-gradient(135deg, #E3F2FD 0%, #F4F8FF 100%);
        border: 1px solid #BBDEFB;
        border-radius: 14px;
        padding: 24px 28px;
        margin-bottom: 18px;
    }
    .sl-hero h1 { color: #1565C0; margin-bottom: 8px; }
    .sl-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .sl-badge-done {
        display: inline-block;
        background-color: #E8F5E9;
        color: #2E7D32;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .sl-badge-info {
        display: inline-block;
        background-color: #E3F2FD;
        color: #1565C0;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
</style>
"""


def ensure_directories() -> None:
    for d in (
        DATABASE_DIR,
        RAW_DIR,
        PROCESSED_DIR,
        VIDEOS_DIR / "static",
        VIDEOS_DIR / "dynamic",
        ASSETS_VIDEOS_DIR,
        ASSETS_IMAGES_DIR,
        CHECKPOINTS_DIR,
        REPORTS_DIR / "charts",
    ):
        d.mkdir(parents=True, exist_ok=True)