import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import inspect

from config import BASE_DIR, DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME
from src.ai_core import SignPredictor
from src.auth_service import authenticate_user
from src.db import engine, get_session, init_db
from src.models import LessonVideo, User
from src.services import get_public_overview, list_lessons, list_signs


def run_all_tests() -> None:
    init_db()

    # 1. Kiểm tra đủ 16 bảng CSDL
    tables = inspect(engine).get_table_names()
    assert len(tables) == 16, f"Kỳ vọng 16 bảng, hiện có {len(tables)}"
    print(f"[PASS] 1. Co so du lieu du {len(tables)} bang SQLAlchemy.")

    # 2. Kiểm tra xác thực Admin & mật khẩu đã mã hóa bcrypt (không lưu plain text)
    user, msg = authenticate_user(DEFAULT_ADMIN_USERNAME, DEFAULT_ADMIN_PASSWORD)
    assert user is not None and user["role"] == "admin", f"Lỗi đăng nhập Admin: {msg}"
    with get_session() as db:
        db_admin = db.query(User).filter_by(username=DEFAULT_ADMIN_USERNAME).first()
        assert db_admin.password_hash.startswith("$2"), "Mật khẩu chưa được mã hóa bcrypt!"
    print("[PASS] 2. Dang nhap Admin va ma hoa mat khau bcrypt hop le.")

    # 3. Kiểm tra từ chối sai mật khẩu
    bad_user, _ = authenticate_user(DEFAULT_ADMIN_USERNAME, "sai_mat_khau_123")
    assert bad_user is None, "Hệ thống cho đăng nhập khi sai mật khẩu!"
    print("[PASS] 3. Chan dang nhap sai mat khau hoat dong dung.")

    # 4. Kiểm tra dữ liệu bài học, ký hiệu & toàn vẹn đường dẫn video
    overview = get_public_overview()
    lessons = list_lessons()
    signs = list_signs()
    assert overview["total_lessons"] > 0 and len(lessons) > 0, "Chưa có bài học nào."
    assert overview["total_signs"] > 0 and len(signs) > 0, "Chưa có ký hiệu nào."

    missing_videos = []
    absolute_paths = []
    with get_session() as db:
        for v in db.query(LessonVideo).all():
            if v.video_path.startswith(("http://", "https://")):
                continue
            if Path(v.video_path).is_absolute():
                absolute_paths.append(v.video_path)
            elif not (BASE_DIR / v.video_path).exists():
                missing_videos.append(v.video_path)

    assert not absolute_paths, f"Phát hiện đường dẫn tuyệt đối (lỗi khi sang máy khác): {absolute_paths}"
    assert not missing_videos, f"Thiếu file video trên đĩa: {missing_videos}"
    print(
        f"[PASS] 4. Bai hoc ({overview['total_lessons']}), ky hieu ({overview['total_signs']}) "
        "va toan bo duong dan video tuong doi deu ton tai."
    )

    # 5. Kiểm tra nạp mô hình AI đang kích hoạt
    predictor = SignPredictor()
    assert predictor.static_model is not None, "Chưa kích hoạt mô hình Static."
    assert predictor.dynamic_model is not None, "Chưa kích hoạt mô hình Dynamic."
    print(
        f"[PASS] 5. Da nap mo hinh AI kich hoat: "
        f"Static={predictor.static_meta['version_name']} ({len(predictor.static_meta['classes'])} lop), "
        f"Dynamic={predictor.dynamic_meta['version_name']} ({len(predictor.dynamic_meta['classes'])} lop)."
    )

    print("\n==> TAT CA 5 NHOM KIEM THU HE THONG DEU DAT 100%!")


if __name__ == "__main__":
    run_all_tests()