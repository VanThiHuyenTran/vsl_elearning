import re
from typing import Dict, Optional, Tuple

import bcrypt
import streamlit as st

from src.db import get_session
from src.models import Role, User

USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,40}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def _user_to_dict(user: User, role_name: str) -> Dict:
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email or "",
        "full_name": user.full_name,
        "role": role_name,
        "is_active": user.is_active,
    }


def register_user(
    username: str, full_name: str, password: str, email: str = ""
) -> Tuple[bool, str]:
    username = username.strip()
    full_name = full_name.strip()
    email = email.strip()

    if not USERNAME_RE.match(username):
        return False, "Tên đăng nhập từ 3–40 ký tự, chỉ gồm chữ, số và ký tự `_ . -`."
    if len(full_name) < 2:
        return False, "Họ và tên phải có ít nhất 2 ký tự."
    if len(password) < 6:
        return False, "Mật khẩu phải có tối thiểu 6 ký tự."
    if email and not EMAIL_RE.match(email):
        return False, "Định dạng email không hợp lệ."

    with get_session() as db:
        if db.query(User).filter(User.username == username).first():
            return False, "Tên đăng nhập đã tồn tại."
        if email and db.query(User).filter(User.email == email).first():
            return False, "Email này đã được đăng ký."

        user_role = db.query(Role).filter_by(name="user").first()
        if not user_role:
            return False, "Lỗi hệ thống: chưa khởi tạo vai trò người dùng."

        new_user = User(
            role_id=user_role.id,
            username=username,
            email=email or None,
            password_hash=hash_password(password),
            full_name=full_name,
            is_active=True,
            is_deleted=False,
        )
        db.add(new_user)
        db.commit()
        return True, "Đăng ký tài khoản thành công! Bạn có thể đăng nhập ngay."


def authenticate_user(username: str, password: str) -> Tuple[Optional[Dict], str]:
    username = username.strip()
    if not username or not password:
        return None, "Vui lòng nhập đầy đủ tên đăng nhập và mật khẩu."

    with get_session() as db:
        user = (
            db.query(User)
            .filter(User.username == username, User.is_deleted == False)  # noqa: E712
            .first()
        )
        if not user or not verify_password(password, user.password_hash):
            return None, "Tên đăng nhập hoặc mật khẩu không chính xác."
        if not user.is_active:
            return None, "Tài khoản của bạn đang bị tạm khóa. Vui lòng liên hệ quản trị viên."

        role = db.query(Role).filter_by(id=user.role_id).first()
        role_name = role.name if role else "user"
        return _user_to_dict(user, role_name), "Đăng nhập thành công."


def get_fresh_user(user_id: int) -> Optional[Dict]:
    """Luôn kiểm tra lại trạng thái & quyền từ CSDL để chống giả mạo session."""
    with get_session() as db:
        user = (
            db.query(User)
            .filter(
                User.id == int(user_id),
                User.is_deleted == False,  # noqa: E712
                User.is_active == True,  # noqa: E712
            )
            .first()
        )
        if not user:
            return None
        role = db.query(Role).filter_by(id=user.role_id).first()
        return _user_to_dict(user, role.name if role else "user")


def update_user_profile(user_id: int, full_name: str, email: str) -> Tuple[bool, str]:
    full_name = full_name.strip()
    email = email.strip()
    if len(full_name) < 2:
        return False, "Họ và tên tối thiểu 2 ký tự."
    if email and not EMAIL_RE.match(email):
        return False, "Định dạng email không hợp lệ."

    with get_session() as db:
        user = db.query(User).filter_by(id=int(user_id), is_deleted=False).first()
        if not user:
            return False, "Không tìm thấy tài khoản."
        if email:
            dup = db.query(User).filter(User.email == email, User.id != user.id).first()
            if dup:
                return False, "Email đã được sử dụng bởi tài khoản khác."
        user.full_name = full_name
        user.email = email or None
        db.commit()
        return True, "Đã cập nhật thông tin cá nhân."


def change_user_password(user_id: int, old_password: str, new_password: str) -> Tuple[bool, str]:
    if len(new_password) < 6:
        return False, "Mật khẩu mới phải có ít nhất 6 ký tự."
    with get_session() as db:
        user = db.query(User).filter_by(id=int(user_id), is_deleted=False).first()
        if not user:
            return False, "Không tìm thấy tài khoản."
        if not verify_password(old_password, user.password_hash):
            return False, "Mật khẩu hiện tại không đúng."
        user.password_hash = hash_password(new_password)
        db.commit()
        return True, "Đổi mật khẩu thành công."


def get_current_user() -> Optional[Dict]:
    session_user = st.session_state.get("user")
    if not session_user or "id" not in session_user:
        return None
    fresh = get_fresh_user(session_user["id"])
    st.session_state["user"] = fresh
    return fresh


def require_login() -> Dict:
    user = get_current_user()
    if not user:
        st.warning("Vui lòng **Đăng nhập** ở Trang chủ để sử dụng chức năng này.")
        st.stop()
    return user


def require_admin() -> Dict:
    user = require_login()
    if user["role"] != "admin":
        st.error("Truy cập bị từ chối: Chức năng này chỉ dành cho **Quản trị viên (Admin)**.")
        st.stop()
    return user