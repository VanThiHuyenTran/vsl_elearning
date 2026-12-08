from pathlib import Path
from src.ui_nav import render_nav

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import BASE_DIR, CUSTOM_CSS, DATA_DIR, LESSON_LEVELS, SIGN_TYPES, VIDEO_EXTS
from src.ai_core import (
    activate_model_version,
    extract_samples_from_video,
    extract_static_from_image,
    list_model_versions,
    train_and_register_model,
)
from src.auth_service import require_admin
from src.db import get_session, init_db
from src.models import ModelTrainingHistory, Sign, SignSample
from src.services import (
    add_lesson_image,
    add_lesson_video,
    create_category,
    create_lesson,
    create_sign,
    import_videos_folder_to_db,
    list_all_users,
    list_categories,
    list_lessons,
    list_signs,
    save_sign_samples,
    save_uploaded_media,
    soft_delete_lesson,
    soft_delete_sign,
    update_lesson,
    update_user_admin,
)

st.set_page_config(page_title="Quản Trị Hệ Thống | SignLearn AI", page_icon="🛠️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
init_db()
render_nav()

# Bảo vệ phân quyền thực sự (kiểm tra từ CSDL)
admin_user = require_admin()

st.title("🛠️ Cổng Quản trị Nội dung & Mô hình AI (Admin)")


def import_extra_datasets_folder(acting_user_id: int) -> dict:
    """Quét data/datasets/static/<MÃ>/ và data/datasets/dynamic/<MÃ>/ để nạp thêm mẫu AI (không gắn vào video bài học)."""
    datasets_root = DATA_DIR / "datasets"
    stats = {"videos_processed": 0, "samples_added": 0, "invalid_frames": 0, "skipped_unknown_sign": 0}
    if not datasets_root.exists():
        return stats

    with get_session() as db:
        sign_map = {
            s.sign_code: (s.id, s.sign_type)
            for s in db.query(Sign).filter_by(is_deleted=False).all()
        }

    for sign_type in ("static", "dynamic"):
        type_dir = datasets_root / sign_type
        if not type_dir.exists():
            continue
        for sign_dir in sorted(type_dir.iterdir()):
            if not sign_dir.is_dir():
                continue
            code = sign_dir.name.strip().upper()
            if code not in sign_map:
                stats["skipped_unknown_sign"] += 1
                continue
            sign_id, db_sign_type = sign_map[code]
            for vid in sorted(sign_dir.iterdir()):
                if not (vid.is_file() and vid.suffix.lower() in VIDEO_EXTS):
                    continue
                src_tag = f"dataset:{code}/{vid.name}"
                with get_session() as db:
                    exists = db.query(SignSample).filter_by(sign_id=sign_id, source=src_tag).first()
                if exists:
                    continue
                samples, invalid_n = extract_samples_from_video(vid, db_sign_type)
                stats["videos_processed"] += 1
                stats["invalid_frames"] += invalid_n
                if samples:
                    added = save_sign_samples(sign_id, db_sign_type, samples, src_tag, acting_user_id)
                    stats["samples_added"] += added
    return stats


tab_import, tab_lessons, tab_signs, tab_ai, tab_users = st.tabs(
    [
        "📥 Nạp bộ Video & Dataset",
        "📚 Quản lý Bài học & Media",
        "🤟 Ký hiệu & Thu thập mẫu AI",
        "🤖 Huấn luyện & Phiên bản AI",
        "👥 Quản lý Người dùng",
    ]
)

# ==================== TAB 1: IMPORT 1-CLICK TỪ THƯ MỤC VIDEO & DATASET ====================
with tab_import:
    st.subheader("1. Nạp bộ video chuẩn từ thư mục `data/videos/`")
    st.write(
        "Quét toàn bộ file trong `data/videos/static/` (20 chữ tĩnh) và `data/videos/dynamic/` (14 ký hiệu động). "
        "Hệ thống sẽ tự tạo bài học, gắn video hướng dẫn, tạo ký hiệu và trích xuất lượt mẫu landmarks đầu tiên."
    )
    if st.button("🚀 Import toàn bộ thư mục `data/videos/` vào CSDL", type="primary"):
        with st.spinner("Đang quét video và trích xuất 21 khớp bàn tay bằng MediaPipe..."):
            res = import_videos_folder_to_db(created_by=admin_user["id"])
        st.success(
            f"Hoàn tất! Tạo mới **{res['lessons_created']}** bài học, **{res['signs_created']}** ký hiệu, "
            f"xử lý **{res['videos_processed']}** video, nạp **{res['samples_added']}** mẫu hợp lệ "
            f"(bỏ qua {res['invalid_frames']} khung hình không thấy tay)."
        )

    st.divider()
    st.subheader("3. Làm mới toàn bộ mẫu Dynamic sang chuẩn 293 chiều")
    st.caption("Chỉ dùng sau khi nâng cấp thuật toán trích xuất đặc trưng động. Không ảnh hưởng đến bài học hay mẫu Static.")
    if st.button("♻️ Xóa mẫu Dynamic cũ & Trích xuất lại toàn bộ (293 chiều)"):
        with st.spinner("Đang xóa mẫu Dynamic cũ và trích xuất lại từ data/videos/ + data/datasets/..."):
            with get_session() as db:
                removed = db.query(SignSample).filter_by(sample_type="dynamic").delete()
                db.commit()
            res_vid = import_videos_folder_to_db(created_by=admin_user["id"])
            res_ds = import_extra_datasets_folder(admin_user["id"])
        st.success(
            f"Đã xóa {removed} mẫu cũ và trích xuất lại tổng cộng "
            f"**{res_vid['samples_added'] + res_ds['samples_added']}** mẫu Dynamic chuẩn 293 chiều!"
        )


# ==================== TAB 2: QUẢN LÝ DANH MỤC, BÀI HỌC & MEDIA ====================
with tab_lessons:
    with st.expander("➕ Thêm danh mục bài học mới"):
        with st.form("add_cat_form"):
            c_name = st.text_input("Tên danh mục (VD: Giao tiếp cơ bản)")
            c_desc = st.text_input("Mô tả danh mục")
            if st.form_submit_button("Tạo danh mục"):
                ok, msg = create_category(c_name, c_desc)
                st.success(msg) if ok else st.error(msg)

    cats = list_categories()
    cat_map = {c["name"]: c["id"] for c in cats}

    sub_list, sub_add, sub_edit, sub_media = st.tabs(
        ["📋 Danh sách", "➕ Thêm bài học", "✏️ Sửa / Xóa mềm", "🎥 Gắn Video & Hình ảnh"]
    )

    with sub_list:
        all_lessons = list_lessons(include_inactive=True)
        if not all_lessons:
            st.info("Chưa có bài học nào.")
        else:
            st.dataframe(pd.DataFrame(all_lessons), use_container_width=True, hide_index=True)

    with sub_add:
        with st.form("add_lesson_form"):
            c1, c2 = st.columns(2)
            l_code = c1.text_input("Mã bài học (VD: VSL_XINCHAO)")
            l_title = c2.text_input("Tên bài học (VD: Giao tiếp cơ bản)")
            c3, c4, c5 = st.columns(3)
            l_cat = c3.selectbox("Danh mục", list(cat_map.keys()))
            l_level = c4.selectbox("Cấp độ", LESSON_LEVELS)
            l_min = c5.number_input("Thời lượng dự kiến (phút)", min_value=1, max_value=120, value=5)
            l_desc = st.text_area("Mô tả ngắn")
            l_guide = st.text_area("Nội dung hướng dẫn chi tiết")
            l_active = st.checkbox("Kích hoạt hiển thị ngay", value=True)
            if st.form_submit_button("Lưu bài học mới", type="primary"):
                ok, msg, _ = create_lesson(
                    l_code, l_title, cat_map[l_cat], l_level, l_desc, l_guide, l_min, l_active
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with sub_edit:
        all_lessons = list_lessons(include_inactive=True)
        if not all_lessons:
            st.info("Chưa có bài học nào để chỉnh sửa.")
        else:
            sel_l = st.selectbox(
                "Chọn bài học:",
                all_lessons,
                format_func=lambda x: f"#{x['id']} [{x['code']}] {x['title']}",
            )
            with st.form("edit_lesson_form"):
                e_title = st.text_input("Tên bài học", value=sel_l["title"])
                ec1, ec2, ec3 = st.columns(3)
                cat_names = list(cat_map.keys())
                e_cat = ec1.selectbox(
                    "Danh mục",
                    cat_names,
                    index=cat_names.index(sel_l["category_name"]) if sel_l["category_name"] in cat_names else 0,
                )
                e_level = ec2.selectbox("Cấp độ", LESSON_LEVELS, index=LESSON_LEVELS.index(sel_l["level"]))
                e_min = ec3.number_input("Thời lượng (phút)", min_value=1, value=int(sel_l["estimated_minutes"]))
                e_desc = st.text_area("Mô tả ngắn", value=sel_l["description"])
                e_guide = st.text_area("Nội dung hướng dẫn", value=sel_l["guide_content"])
                e_active = st.checkbox("Đang hoạt động", value=bool(sel_l["is_active"]))
                if st.form_submit_button("Cập nhật bài học", type="primary"):
                    ok, msg = update_lesson(
                        sel_l["id"], e_title, cat_map[e_cat], e_level, e_desc, e_guide, e_min, e_active
                    )
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            st.divider()
            confirm_del_l = st.checkbox(
                f"Tôi xác nhận muốn xóa mềm bài học `{sel_l['title']}` (lịch sử kiểm tra của học viên vẫn được giữ lại)."
            )
            if st.button("🗑️ Xóa mềm bài học", disabled=not confirm_del_l):
                ok, msg = soft_delete_lesson(sel_l["id"])
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with sub_media:
        all_lessons = list_lessons(include_inactive=True)
        if not all_lessons:
            st.info("Hãy tạo bài học trước khi tải lên video/hình ảnh.")
        else:
            m_lesson = st.selectbox(
                "Chọn bài học cần gắn Video / Hình ảnh:",
                all_lessons,
                format_func=lambda x: f"[{x['code']}] {x['title']}",
                key="media_lesson_sel",
            )
            mc1, mc2 = st.columns(2)
            with mc1:
                st.markdown("**Tải lên Video hoặc nhập link YouTube**")
                v_title = st.text_input("Tiêu đề video", value=f"Hướng dẫn {m_lesson['title']}")
                v_file = st.file_uploader("Upload file video (.mp4, .mov, .webm)", type=["mp4", "mov", "webm", "avi"])
                v_url = st.text_input("Hoặc dán link YouTube / đường dẫn video")
                vs1, vs2 = st.columns(2)
                v_start = vs1.number_input("Giây bắt đầu", min_value=0, value=0)
                v_end = vs2.number_input("Giây kết thúc (0 = hết)", min_value=0, value=0)
                if st.button("Lưu Video hướng dẫn", type="primary"):
                    final_path = save_uploaded_media(v_file, "video") if v_file else v_url
                    ok, msg = add_lesson_video(m_lesson["id"], v_title, final_path, v_start, v_end)
                    st.success(msg) if ok else st.error(msg)

            with mc2:
                st.markdown("**Tải lên Hình ảnh minh họa**")
                im_cap = st.text_input("Chú thích hình ảnh", value=f"Minh họa {m_lesson['title']}")
                im_file = st.file_uploader("Upload hình ảnh (.png, .jpg, .webp)", type=["png", "jpg", "jpeg", "webp"])
                if st.button("Lưu Hình ảnh minh họa", type="primary"):
                    if not im_file:
                        st.error("Vui lòng chọn tệp hình ảnh.")
                    else:
                        img_rel = save_uploaded_media(im_file, "image")
                        ok, msg = add_lesson_image(m_lesson["id"], im_cap, img_rel)
                        st.success(msg) if ok else st.error(msg)


# ==================== TAB 3: QUẢN LÝ KÝ HIỆU & THU THẬP MẪU DỮ LIỆU AI ====================
with tab_signs:
    st.info(
        "Lưu ý quy trình AI: Thêm ký hiệu mới **không** làm mô hình tự nhận diện được ngay. "
        "Admin cần thu thập mẫu gán nhãn bên dưới, sau đó chuyển sang tab **Huấn luyện & Phiên bản AI** để huấn luyện và kích hoạt phiên bản mới."
    )

    all_lessons = list_lessons(include_inactive=True)
    lesson_choices = {"Không gắn bài học": None}
    for l in all_lessons:
        lesson_choices[f"[{l['code']}] {l['title']}"] = l["id"]

    sc1, sc2 = st.columns([1.2, 1.8], gap="large")
    with sc1:
        st.subheader("Thêm ký hiệu mới")
        with st.form("add_sign_form"):
            s_code = st.text_input("Mã ký hiệu không dấu (VD: XIN_CHAO, CAM_ON)")
            s_name = st.text_input("Tên ký hiệu hiển thị (VD: Xin chào)")
            s_type = st.selectbox("Loại ký hiệu", SIGN_TYPES)
            s_lesson_key = st.selectbox("Thuộc bài học", list(lesson_choices.keys()))
            s_desc = st.text_area("Mô tả động tác")
            if st.form_submit_button("Thêm ký hiệu", type="primary"):
                ok, msg, _ = create_sign(s_code, s_name, s_type, lesson_choices[s_lesson_key], s_desc)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with sc2:
        st.subheader("Thu thập & Bổ sung mẫu dữ liệu AI (không mất mẫu cũ)")
        signs = list_signs()
        if not signs:
            st.info("Chưa có ký hiệu nào. Hãy Import bộ video ở Tab 1 hoặc tạo ký hiệu mới ở cột bên trái.")
        else:
            sel_s = st.selectbox(
                "Chọn ký hiệu cần bổ sung mẫu AI:",
                signs,
                format_func=lambda x: f"[{x['sign_code']}] {x['name']} ({x['sign_type']}) — Hiện có {x['sample_count']} mẫu",
            )
            col_m1, col_m2 = st.tabs(["📁 Upload Video/Ảnh mẫu", "📸 Chụp mẫu trực tiếp từ Camera (Static)"])

            with col_m1:
                up_files = st.file_uploader(
                    "Chọn 1 hoặc nhiều file video/ảnh thực hiện ký hiệu này",
                    type=["mp4", "mov", "webm", "avi", "png", "jpg", "jpeg"],
                    accept_multiple_files=True,
                )
                if st.button("Trích xuất landmarks & Lưu vào CSDL", type="primary"):
                    if not up_files:
                        st.error("Vui lòng chọn ít nhất 1 tệp.")
                    else:
                        total_added = 0
                        total_inv = 0
                        with st.spinner("Đang trích xuất landmarks MediaPipe..."):
                            for uf in up_files:
                                suffix = Path(uf.name).suffix.lower()
                                if suffix in VIDEO_EXTS:
                                    rel_p = save_uploaded_media(uf, "video")
                                    samples, inv = extract_samples_from_video(BASE_DIR / rel_p, sel_s["sign_type"])
                                    total_inv += inv
                                    total_added += save_sign_samples(
                                        sel_s["id"], sel_s["sign_type"], samples, f"upload_vid:{uf.name}", admin_user["id"]
                                    )
                                elif sel_s["sign_type"] == "static":
                                    bgr = cv2.imdecode(np.asarray(bytearray(uf.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
                                    vec, hand, _ = extract_static_from_image(bgr)
                                    if vec is not None:
                                        total_added += save_sign_samples(
                                            sel_s["id"], "static", [(vec.tolist(), hand)], f"upload_img:{uf.name}", admin_user["id"]
                                        )
                                    else:
                                        total_inv += 1
                        st.success(f"Đã cộng thêm **{total_added}** mẫu hợp lệ cho `{sel_s['sign_code']}` (bỏ qua {total_inv} khung lỗi).")
                        st.rerun()

            with col_m2:
                if sel_s["sign_type"] != "static":
                    st.info("Ký hiệu động cần upload clip video ngắn (1–2 giây/lượt) ở tab bên cạnh.")
                else:
                    cam_shot = st.camera_input(f"Chụp mẫu tay cho `{sel_s['sign_code']}`", key=f"admin_collect_{sel_s['id']}")
                    if cam_shot is not None:
                        bgr = cv2.imdecode(np.asarray(bytearray(cam_shot.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
                        vec, hand, annotated = extract_static_from_image(bgr)
                        if vec is None:
                            st.warning("Không phát hiện bàn tay trong ảnh chụp.")
                        else:
                            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width=320)
                            if st.button("Lưu mẫu chụp này vào CSDL", type="primary"):
                                added = save_sign_samples(
                                    sel_s["id"], "static", [(vec.tolist(), hand)], "admin_camera", admin_user["id"]
                                )
                                st.success(f"Đã lưu +{added} mẫu cho `{sel_s['sign_code']}`!")
                                st.rerun()

    st.divider()
    signs_all = list_signs()
    if signs_all:
        st.dataframe(pd.DataFrame(signs_all), use_container_width=True, hide_index=True)
        del_s = st.selectbox("Chọn ký hiệu cần xóa mềm:", signs_all, format_func=lambda x: f"[{x['sign_code']}] {x['name']}")
        chk_del_s = st.checkbox(f"Xác nhận xóa mềm ký hiệu `{del_s['sign_code']}`")
        if st.button("🗑️ Xóa mềm ký hiệu", disabled=not chk_del_s):
            ok, msg = soft_delete_sign(del_s["id"])
            st.success(msg) if ok else st.error(msg)
            st.rerun()


# ==================== TAB 4: HUẤN LUYỆN, ĐÁNH GIÁ & QUẢN LÝ PHIÊN BẢN AI ====================
with tab_ai:
    st.subheader("1. Huấn luyện phiên bản mô hình mới")
    with st.form("train_ai_form"):
        t1, t2, t3 = st.columns(3)
        tr_type = t1.selectbox(
            "Nhóm mô hình",
            SIGN_TYPES,
            format_func=lambda x: (
                "Static (63 đặc trưng hình dáng tay)"
                if x == "static"
                else "Dynamic (293 đặc trưng: 3 mốc tay + quỹ đạo + động học)"
            ),
        )
        tr_algo = t2.selectbox("Thuật toán phân loại", ["Ensemble", "SVM", "MLP", "RandomForest"])
        tr_aug = t3.checkbox("Tăng cường dữ liệu nhẹ trên tập Train", value=True)
        tr_notes = st.text_input("Ghi chú phiên bản huấn luyện", placeholder="VD: Bổ sung thêm clip nhóm quay lần 2")
        submit_train = st.form_submit_button("🧠 Bắt đầu Huấn luyện & Đánh giá", type="primary")

    if submit_train:
        with st.spinner("Đang làm sạch dữ liệu, chia Train/Validation/Test và huấn luyện..."):
            ok, msg, rep = train_and_register_model(
                model_type=tr_type,
                algorithm=tr_algo,
                trained_by_user_id=admin_user["id"],
                use_augmentation=tr_aug,
                notes=tr_notes,
            )
        if ok and rep:
            st.success(msg)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Test Accuracy", f"{rep['accuracy'] * 100:.2f}%")
            r2.metric("Precision", f"{rep['precision'] * 100:.2f}%")
            r3.metric("Recall", f"{rep['recall'] * 100:.2f}%")
            r4.metric("F1-Score", f"{rep['f1_score'] * 100:.2f}%")
            st.caption(
                f"Chia tập dữ liệu: Train={rep['train_samples']}, Val={rep['val_samples']} (Val Acc: {rep['val_accuracy']*100:.1f}%), "
                f"Test={rep['test_samples']} | Đã lọc lỗi={rep['removed_invalid']}, khử trùng={rep['removed_duplicates']}."
            )
            fig_cm = px.imshow(
                rep["confusion_matrix"],
                x=rep["classes"],
                y=rep["classes"],
                text_auto=True,
                color_continuous_scale="Blues",
                title=f"Confusion Matrix — {rep['version_name']}",
                labels={"x": "Dự đoán", "y": "Thực tế", "color": "Số mẫu"},
            )
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.error(msg)

    st.divider()
    st.subheader("2. Quản lý phiên bản mô hình (Kích hoạt / Quay lại phiên bản cũ)")
    versions = list_model_versions()
    if not versions:
        st.info("Chưa có phiên bản mô hình AI nào được lưu.")
    else:
        v_df = pd.DataFrame(
            [
                {
                    "ID": v["id"],
                    "Phiên bản": v["version_name"],
                    "Nhóm": v["model_type"],
                    "Thuật toán": v["algorithm"],
                    "Số lớp": len(v["classes"]),
                    "Số mẫu": v["sample_count"],
                    "Accuracy (%)": round(v["accuracy"] * 100, 2),
                    "F1 (%)": round(v["f1_score"] * 100, 2),
                    "Trạng thái": "✅ Đang kích hoạt" if v["is_active"] else "Chờ / Dự phòng",
                    "Ngày tạo": v["created_at"],
                }
                for v in versions
            ]
        )
        st.dataframe(v_df, use_container_width=True, hide_index=True)

        sel_ver = st.selectbox(
            "Chọn phiên bản để xem Ma trận nhầm lẫn hoặc Kích hoạt / Rollback:",
            versions,
            format_func=lambda v: f"#{v['id']} | {v['version_name']} ({v['model_type']}) — Acc {v['accuracy']*100:.1f}%",
        )
        vc1, vc2 = st.columns([1, 2])
        with vc1:
            if st.button("✅ Kích hoạt phiên bản này", type="primary", use_container_width=True):
                ok, msg = activate_model_version(sel_ver["id"])
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
            st.write(f"**Danh sách lớp ({len(sel_ver['classes'])}):** {', '.join(sel_ver['classes'])}")
            st.write(f"**Precision:** {sel_ver['precision']*100:.2f}% | **Recall:** {sel_ver['recall']*100:.2f}%")
        with vc2:
            fig_vcm = px.imshow(
                sel_ver["confusion_matrix"],
                x=sel_ver["classes"],
                y=sel_ver["classes"],
                text_auto=True,
                color_continuous_scale="Blues",
                title=f"Confusion Matrix — {sel_ver['version_name']}",
            )
            st.plotly_chart(fig_vcm, use_container_width=True)

    with st.expander("📜 Nhật ký các lần huấn luyện (ModelTrainingHistory)"):
        with get_session() as db:
            logs = db.query(ModelTrainingHistory).order_by(ModelTrainingHistory.created_at.desc()).limit(30).all()
        if not logs:
            st.caption("Chưa có lịch sử huấn luyện.")
        else:
            log_df = pd.DataFrame(
                [
                    {
                        "Thời gian": lg.created_at.strftime("%Y-%m-%d %H:%M"),
                        "Nhóm": lg.model_type,
                        "Thuật toán": lg.algorithm,
                        "Tổng mẫu": lg.total_samples,
                        "Train/Val/Test": f"{lg.train_samples}/{lg.val_samples}/{lg.test_samples}",
                        "Lọc lỗi/Trùng": f"{lg.removed_invalid}/{lg.removed_duplicates}",
                        "Trạng thái": lg.status,
                        "Ghi chú": lg.notes or "",
                    }
                    for lg in logs
                ]
            )
            st.dataframe(log_df, use_container_width=True, hide_index=True)


# ==================== TAB 5: QUẢN LÝ NGƯỜI DÙNG ====================
with tab_users:
    users_list = list_all_users()
    st.dataframe(pd.DataFrame(users_list), use_container_width=True, hide_index=True)

    if users_list:
        sel_u = st.selectbox(
            "Chọn tài khoản cần phân quyền / khóa mở:",
            users_list,
            format_func=lambda u: f"#{u['id']} @{u['username']} ({u['full_name']}) — {u['role']}",
        )
        uc1, uc2 = st.columns(2)
        new_role = uc1.selectbox("Vai trò", ["user", "admin"], index=0 if sel_u["role"] == "user" else 1)
        new_active = uc2.checkbox("Tài khoản đang hoạt động", value=bool(sel_u["is_active"]))
        if st.button("Lưu phân quyền người dùng", type="primary"):
            ok, msg = update_user_admin(sel_u["id"], new_role, new_active, admin_user["id"])
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)