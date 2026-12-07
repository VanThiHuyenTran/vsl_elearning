import bcrypt
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from config import (
    DATABASE_URL,
    DEFAULT_ADMIN_EMAIL,
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
    ensure_directories,
)
from src.models import Base, Category, Role, User

ensure_directories()

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    future=True,
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_session():
    return SessionLocal()


def _hash_pw(plain_password: str) -> str:
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def init_db() -> None:
    """Khởi tạo 16 bảng và dữ liệu hệ thống tối thiểu (Roles, Admin, Categories)."""
    ensure_directories()
    Base.metadata.create_all(bind=engine)

    with get_session() as db:
        # 1. Seed Roles
        for role_name, desc in [
            ("admin", "Quản trị viên hệ thống, nội dung và mô hình AI"),
            ("user", "Học viên học tập, thực hành và kiểm tra"),
        ]:
            if not db.query(Role).filter_by(name=role_name).first():
                db.add(Role(name=role_name, description=desc))
        db.commit()

        # 2. Seed tài khoản Admin mặc định (mã hóa bcrypt)
        admin_role = db.query(Role).filter_by(name="admin").first()
        if admin_role and not db.query(User).filter_by(username=DEFAULT_ADMIN_USERNAME).first():
            db.add(
                User(
                    role_id=admin_role.id,
                    username=DEFAULT_ADMIN_USERNAME,
                    email=DEFAULT_ADMIN_EMAIL,
                    password_hash=_hash_pw(DEFAULT_ADMIN_PASSWORD),
                    full_name="Quản trị viên SignLearn AI",
                    is_active=True,
                    is_deleted=False,
                )
            )
            db.commit()

        # 3. Seed 3 danh mục cơ bản của VSL (không tạo số liệu thống kê giả)
        for cat_name, cat_desc in [
            ("Nguyên âm", "Nhóm các nguyên âm trong bảng chữ cái Ngôn ngữ Ký hiệu Việt Nam."),
            ("Phụ âm", "Nhóm các phụ âm trong bảng chữ cái Ngôn ngữ Ký hiệu Việt Nam."),
            ("Dấu thanh", "Nhóm 5 dấu thanh tiếng Việt (Sắc, Huyền, Hỏi, Ngã, Nặng)."),
        ]:
            if not db.query(Category).filter_by(name=cat_name).first():
                db.add(Category(name=cat_name, description=cat_desc))
        db.commit()