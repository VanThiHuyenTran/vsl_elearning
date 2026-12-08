from pathlib import Path
from src.ui_nav import render_nav

import streamlit as st
import base64

from config import BASE_DIR, CUSTOM_CSS, LESSON_LEVELS
from src.auth_service import get_current_user
from src.db import init_db
from src.services import (
    get_completed_lesson_ids,
    get_lesson_detail,
    list_categories,
    list_lessons,
    toggle_lesson_completion,
)

st.set_page_config(page_title="Học Ký Hiệu | SignLearn AI", page_icon="📚", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
init_db()
render_nav()

def render_media_video(video_path: str, start_sec: int = 0, end_sec: int = 0) -> None:
    clean_path = (video_path or "").strip().replace("\\", "/")
    if clean_path.startswith(("http://", "https://")):
        if end_sec > start_sec:
            st.video(clean_path, start_time=start_sec, end_time=end_sec)
        else:
            st.video(clean_path, start_time=start_sec)
        return

    full_p = BASE_DIR / clean_path
    if not full_p.exists():
        st.error(f"Không tìm thấy tệp video tại `{clean_path}`.")
        return
    size_bytes = full_p.stat().st_size
    if size_bytes == 0:
        st.error(f"Tệp `{clean_path}` bị rỗng (0 KB).")
        return

    mime_map = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/mp4"}
    mime = mime_map.get(full_p.suffix.lower(), "video/mp4")

    if size_bytes <= 15 * 1024 * 1024:
        b64 = base64.b64encode(full_p.read_bytes()).decode("ascii")
        st.markdown(
            f"""
            <video src="data:{mime};base64,{b64}"
                   controls playsinline preload="metadata"
                   style="width:100%; max-height:480px; border-radius:10px; background:#000;">
                Trình duyệt không hỗ trợ phát video này.
            </video>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.video(full_p.read_bytes(), format=mime)


def render_media_image(image_path: str, caption: str = "") -> None:
    if image_path.startswith(("http://", "https://")):
        st.image(image_path, caption=caption, use_container_width=True)
    else:
        full_p = BASE_DIR / image_path
        if full_p.exists():
            st.image(str(full_p), caption=caption, use_container_width=True)
        else:
            st.warning(f"Không tìm thấy tệp hình ảnh tại `{image_path}`.")


st.title("📚 Thư viện Bài học Ngôn ngữ Ký hiệu")

user = get_current_user()
completed_ids = get_completed_lesson_ids(user["id"]) if user else set()

# -------------------- TÌM KIẾM & BỘ LỌC --------------------
categories = list_categories()
cat_options = {"Tất cả": None}
for c in categories:
    cat_options[c["name"]] = c["id"]

f1, f2, f3 = st.columns([2, 1.2, 1.2])
search_kw = f1.text_input("Tìm kiếm bài học theo tên, mã hoặc mô tả", placeholder="Ví dụ: Chữ A, Dấu Sắc...")
selected_cat_name = f2.selectbox("Danh mục", list(cat_options.keys()))
selected_level = f3.selectbox("Cấp độ", ["Tất cả"] + LESSON_LEVELS)

lessons = list_lessons(
    search=search_kw,
    category_id=cat_options[selected_cat_name],
    level=selected_level,
    include_inactive=False,
)

if not lessons:
    st.info("Chưa có bài học nào khớp với điều kiện tìm kiếm/lọc.")
    st.stop()

st.caption(f"Hiển thị **{len(lessons)}** bài học.")

col_list, col_detail = st.columns([1.05, 1.95], gap="large")

with col_list:
    st.subheader("Danh sách bài học")

    def _format_lesson(idx: int) -> str:
        item = lessons[idx]
        mark = "✅ " if item["id"] in completed_ids else ""
        return f"{mark}[{item['code']}] {item['title']} — {item['level']}"

    selected_idx = st.radio(
        "Chọn bài học để xem chi tiết:",
        range(len(lessons)),
        format_func=_format_lesson,
        label_visibility="collapsed",
    )
    selected_lesson = lessons[selected_idx]

with col_detail:
    # Tăng lượt xem 1 lần khi chuyển sang bài học khác
    prev_viewed = st.session_state.get("last_viewed_lesson_id")
    inc_view = prev_viewed != selected_lesson["id"]
    detail = get_lesson_detail(selected_lesson["id"], increment_view=inc_view)
    st.session_state["last_viewed_lesson_id"] = selected_lesson["id"]

    if not detail:
        st.error("Không thể tải chi tiết bài học.")
        st.stop()

    is_done = detail["id"] in completed_ids
    header_c1, header_c2 = st.columns([3, 1])
    header_c1.subheader(f"{detail['title']} (`{detail['code']}`)")
    if is_done:
        header_c2.markdown('<span class="sl-badge-done">✅ Đã hoàn thành</span>', unsafe_allow_html=True)

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Danh mục", detail["category_name"])
    i2.metric("Cấp độ", detail["level"])
    i3.metric("Thời lượng", f"{detail['estimated_minutes']} phút")
    i4.metric("Lượt xem", detail["view_count"])

    st.markdown(f"**Mô tả:** {detail['description']}")
    if detail["guide_content"] and detail["guide_content"] != detail["description"]:
        with st.expander("📖 Nội dung hướng dẫn chi tiết", expanded=True):
            st.write(detail["guide_content"])

    # Video hướng dẫn
    st.markdown("### 🎥 Video hướng dẫn")
    if detail["videos"]:
        for v in detail["videos"]:
            st.caption(v["title"])
            render_media_video(v["video_path"], v["start_sec"], v["end_sec"])
    else:
        st.info("Bài học này chưa có video hướng dẫn.")

    # Hình ảnh minh họa
    if detail["images"]:
        st.markdown("### 🖼️ Hình ảnh minh họa")
        img_cols = st.columns(min(2, len(detail["images"])))
        for idx_im, im in enumerate(detail["images"]):
            with img_cols[idx_im % len(img_cols)]:
                render_media_image(im["image_path"], im["caption"])

    # Ký hiệu thuộc bài học
    st.markdown("### 🤟 Ký hiệu thuộc bài học")
    if detail["signs"]:
        for s in detail["signs"]:
            kind = "Ký hiệu tĩnh (Static)" if s["sign_type"] == "static" else "Ký hiệu động (Dynamic)"
            st.markdown(f"- **`{s['sign_code']}` — {s['name']}** (*{kind}*): {s['description']}")
    else:
        st.caption("Chưa gắn ký hiệu nào cho bài học này.")

    st.divider()

    # Đánh dấu hoàn thành & chuyển sang thực hành
    act1, act2 = st.columns(2)
    with act1:
        if user:
            btn_label = "Hủy đánh dấu hoàn thành" if is_done else "✅ Đánh dấu đã hoàn thành bài học"
            if st.button(btn_label, use_container_width=True):
                toggle_lesson_completion(user["id"], detail["id"], not is_done)
                st.success("Đã cập nhật tiến độ học tập!")
                st.rerun()
        else:
            st.info("Đăng nhập ở Trang chủ để lưu tiến độ hoàn thành bài học.")

    with act2:
        if st.button("📷 Thực hành bài học này qua Camera →", type="primary", use_container_width=True):
            st.session_state["practice_lesson_id"] = detail["id"]
            st.switch_page("pages/2_Kiem_Tra_Camera.py")