from pathlib import Path
from src.ui_nav import render_nav

import streamlit as st

from config import BASE_DIR, CUSTOM_CSS
from src.ai_core import SignPredictor
from src.auth_service import (
    authenticate_user,
    change_user_password,
    get_current_user,
    register_user,
    update_user_profile,
)
from src.db import init_db
from src.services import get_public_overview, list_categories, list_lessons

st.set_page_config(
    page_title="SignLearn AI | Học Ngôn Ngữ Ký Hiệu",
    page_icon="🤟",
    layout="wide",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
init_db()
render_nav()

def render_sidebar() -> None:
    st.sidebar.markdown("## 🤟 SignLearn AI")
    st.sidebar.caption("Nền tảng học Ngôn ngữ Ký hiệu tích hợp AI")
    st.sidebar.divider()

    user = get_current_user()
    if user:
        role_label = "Quản trị viên (Admin)" if user["role"] == "admin" else "Học viên (User)"
        st.sidebar.success(f"**{user['full_name']}**\n\n@{user['username']} • `{role_label}`")

        with st.sidebar.expander("⚙️ Quản lý thông tin cá nhân"):
            with st.form("profile_update_form"):
                new_name = st.text_input("Họ và tên", value=user["full_name"])
                new_email = st.text_input("Email", value=user["email"])
                if st.form_submit_button("Lưu thay đổi", use_container_width=True):
                    ok, msg = update_user_profile(user["id"], new_name, new_email)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            with st.form("change_pw_form"):
                old_pw = st.text_input("Mật khẩu hiện tại", type="password")
                new_pw = st.text_input("Mật khẩu mới (>= 6 ký tự)", type="password")
                if st.form_submit_button("Đổi mật khẩu", use_container_width=True):
                    ok, msg = change_user_password(user["id"], old_pw, new_pw)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

        if st.sidebar.button("Đăng xuất", use_container_width=True):
            st.session_state["user"] = None
            st.rerun()
    else:
        tab_login, tab_reg = st.sidebar.tabs(["Đăng nhập", "Đăng ký"])
        with tab_login:
            with st.form("login_form"):
                username = st.text_input("Tên đăng nhập")
                password = st.text_input("Mật khẩu", type="password")
                if st.form_submit_button("Đăng nhập", type="primary", use_container_width=True):
                    acc, msg = authenticate_user(username, password)
                    if acc:
                        st.session_state["user"] = acc
                        st.rerun()
                    else:
                        st.error(msg)
            st.caption("Tài khoản quản trị khởi tạo: `admin` / `Admin@123`")

        with tab_reg:
            with st.form("register_form"):
                r_user = st.text_input("Tên đăng nhập (3–40 ký tự)")
                r_name = st.text_input("Họ và tên")
                r_email = st.text_input("Email (không bắt buộc)")
                r_pass = st.text_input("Mật khẩu (>= 6 ký tự)", type="password")
                r_pass2 = st.text_input("Nhập lại mật khẩu", type="password")
                if st.form_submit_button("Tạo tài khoản", type="primary", use_container_width=True):
                    if r_pass != r_pass2:
                        st.error("Mật khẩu nhập lại không khớp.")
                    else:
                        ok, msg = register_user(r_user, r_name, r_pass, r_email)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)


render_sidebar()

# -------------------- BANNER GIỚI THIỆU --------------------
st.markdown(
    """
    <div class="sl-hero">
        <h1>🤟 SignLearn AI — Học Ngôn ngữ Ký hiệu Việt Nam</h1>
        <p style="font-size:1.05rem; color:#334155; margin-bottom:0;">
            Học bảng chữ cái và dấu thanh trực quan qua video chuẩn, thực hành nhận diện cử chỉ tay thời gian thực
            bằng MediaPipe & Machine Learning, theo dõi tiến độ cá nhân hóa bằng dữ liệu thực tế.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------- THỐNG KÊ TỔNG QUAN THỰC TẾ --------------------
overview = get_public_overview()
predictor = SignPredictor()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Bài học đang mở", overview["total_lessons"])
m2.metric("Ký hiệu trong hệ thống", overview["total_signs"])
m3.metric("Mẫu dữ liệu AI hợp lệ", overview["total_samples"])
m4.metric("Mô hình AI đang kích hoạt", f"{overview['active_models']} / 2")

# Trạng thái phạm vi mô hình AI trung thực
st.divider()
col_ai1, col_ai2 = st.columns(2)
with col_ai1:
    if predictor.static_meta:
        classes_str = ", ".join(predictor.static_meta["classes"])
        st.success(
            f"**Mô hình Ký hiệu Tĩnh (Static):** `{predictor.static_meta['version_name']}` "
            f"(Test Acc: **{predictor.static_meta['accuracy'] * 100:.1f}%**, "
            f"hỗ trợ {len(predictor.static_meta['classes'])} ký hiệu: {classes_str})"
        )
    else:
        st.info(
            "**Mô hình Ký hiệu Tĩnh (Static):** Chưa kích hoạt. "
            "Admin vui lòng vào trang **Quản Lý Bài Học** để nạp dữ liệu và huấn luyện."
        )

with col_ai2:
    if predictor.dynamic_meta:
        classes_str = ", ".join(predictor.dynamic_meta["classes"])
        st.success(
            f"**Mô hình Ký hiệu Động (Dynamic):** `{predictor.dynamic_meta['version_name']}` "
            f"(Test Acc: **{predictor.dynamic_meta['accuracy'] * 100:.1f}%**, "
            f"hỗ trợ {len(predictor.dynamic_meta['classes'])} ký hiệu: {classes_str})"
        )
    else:
        st.info(
            "**Mô hình Ký hiệu Động (Dynamic):** Chưa kích hoạt. "
            "Cần tối thiểu 3 mẫu độc lập cho mỗi ký hiệu động trước khi huấn luyện."
        )

# -------------------- LỢI ÍCH & TÍNH NĂNG NỔI BẬT --------------------
st.subheader("Vì sao nên học với SignLearn AI?")
b1, b2, b3 = st.columns(3)
with b1:
    st.markdown(
        """
        <div class="sl-card">
            <h4>🎥 Video & Hình ảnh trực quan</h4>
            <p>Học đúng chuẩn động tác tay theo từng nhóm Nguyên âm, Phụ âm và Dấu thanh, kèm giải thích chi tiết từng bước.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with b2:
    st.markdown(
        """
        <div class="sl-card">
            <h4>📷 Nhận diện AI qua Camera</h4>
            <p>Phát hiện 21 điểm khớp bàn tay bằng MediaPipe, hỗ trợ luyện tập tự do, luyện tập theo bài và kiểm tra chấm điểm.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with b3:
    st.markdown(
        """
        <div class="sl-card">
            <h4>📊 Phân tích tiến độ thực tế</h4>
            <p>Ghi nhận lịch sử luyện tập, điểm kiểm tra và tự động chỉ ra các ký hiệu bạn thường làm sai để ôn tập lại.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------- DANH MỤC & BÀI HỌC CÔNG KHAI --------------------
st.subheader("Danh mục bài học hiện có")
cats = list_categories()
lessons = list_lessons()

if not lessons:
    st.warning(
        "Hiện chưa có bài học nào trong CSDL. Hãy đăng nhập tài khoản **Admin** và vào trang "
        "**Quản Lý Bài Học** để bấm nút **Import toàn bộ thư mục data/videos/**."
    )
else:
    cat_cols = st.columns(max(1, len(cats)))
    for col, c in zip(cat_cols, cats):
        cnt = sum(1 for l in lessons if l["category_id"] == c["id"])
        with col:
            st.markdown(
                f"""
                <div class="sl-card">
                    <span class="sl-badge-info">{cnt} bài học</span>
                    <h4 style="margin-top:8px;">{c['name']}</h4>
                    <p style="color:#475569; font-size:0.92rem;">{c['description']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Các bài học nổi bật")
    featured = lessons[:6]
    f_cols = st.columns(3)
    for i, item in enumerate(featured):
        with f_cols[i % 3]:
            st.markdown(
                f"""
                <div class="sl-card">
                    <span class="sl-badge-info">{item['category_name']} • {item['level']}</span>
                    <h4 style="margin-top:8px;">{item['title']}</h4>
                    <p style="color:#475569; font-size:0.9rem;">{item['description']}</p>
                    <small style="color:#64748B;">⏱️ {item['estimated_minutes']} phút • 🤟 {item['sign_count']} ký hiệu • 👁️ {item['view_count']} lượt xem</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.button("Khám phá toàn bộ thư viện bài học →", type="primary"):
        st.switch_page("pages/1_Hoc_Ky_Hieu.py")