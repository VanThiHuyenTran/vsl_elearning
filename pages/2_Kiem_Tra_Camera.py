import threading
import time
from collections import deque
from src.ui_nav import render_nav

import av
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from config import CONFIDENCE_THRESHOLD, CUSTOM_CSS, DYNAMIC_SEQ_LEN, LESSON_LEVELS
from src.ai_core import SignPredictor, extract_static_from_image
from src.auth_service import require_login
from src.db import init_db
from src.services import (
    create_quiz_for_user,
    get_lesson_detail,
    list_lessons,
    list_signs,
    log_practice_event,
    submit_quiz_result,
)

st.set_page_config(page_title="Thực Hành & Kiểm Tra Camera | SignLearn AI", page_icon="📷", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
init_db()
render_nav()
user = require_login()

st.title("📷 Thực hành & Kiểm tra Nhận diện qua Camera")

# Thanh chỉnh ngưỡng tin cậy
with st.sidebar:
    st.subheader("Cấu hình nhận diện AI")
    conf_threshold = st.slider(
        "Ngưỡng tin cậy tối thiểu",
        min_value=0.40,
        max_value=0.95,
        value=float(CONFIDENCE_THRESHOLD),
        step=0.05,
        help="Các dự đoán có độ tin cậy thấp hơn ngưỡng này sẽ báo 'Chưa chắc chắn'.",
    )

predictor = SignPredictor(confidence_threshold=conf_threshold)

# Thông báo minh bạch phạm vi mô hình đang hoạt động
s_classes = predictor.static_meta["classes"] if predictor.static_meta else []
d_classes = predictor.dynamic_meta["classes"] if predictor.dynamic_meta else []
all_supported_codes = sorted(set(s_classes + d_classes))

if not all_supported_codes:
    st.warning(
        "Chưa có mô hình AI nào được kích hoạt. "
        "Admin cần vào trang **Quản Lý Bài Học → Huấn luyện AI** để huấn luyện và kích hoạt ít nhất 1 phiên bản mô hình trước khi nhận diện."
    )
    st.stop()

st.caption(
    f"Mô hình đang hoạt động hỗ trợ **{len(s_classes)} ký hiệu tĩnh** và **{len(d_classes)} ký hiệu động** "
    f"(Ngưỡng tin cậy: {conf_threshold:.0%})."
)


# -------------------- WEBRTC VIDEO PROCESSOR --------------------
class SignRecognitionProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.predictor = SignPredictor(confidence_threshold=CONFIDENCE_THRESHOLD)

        self.mode = "static"  # 'static' hoặc 'dynamic'
        self.target_code = ""
        self.hand_detected = False
        self.latest_label = None
        self.latest_conf = 0.0
        self.latest_status = "WAITING"  # WAITING | NO_HAND | OK | UNCERTAIN | NO_MODEL | RECORDING
        self.recording = False
        self.seq_landmarks = deque(maxlen=DYNAMIC_SEQ_LEN)

    def configure(self, mode: str, target_code: str, threshold: float) -> None:
        with self.lock:
            self.predictor.threshold = threshold
            if self.mode != mode or self.target_code != target_code:
                self.mode = mode
                self.target_code = target_code
                self.latest_label = None
                self.latest_conf = 0.0
                self.latest_status = "WAITING"
                self.recording = False
                self.seq_landmarks.clear()

    def start_dynamic_recording(self) -> None:
        with self.lock:
            self.seq_landmarks.clear()
            self.recording = True
            self.latest_label = None
            self.latest_conf = 0.0
            self.latest_status = "RECORDING"

    def get_state(self):
        with self.lock:
            return (
                self.hand_detected,
                self.latest_label,
                self.latest_conf,
                self.latest_status,
                len(self.seq_landmarks),
                self.recording,
            )

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        with self.lock:
            mode = self.mode
            recording = self.recording

        if res.multi_hand_landmarks:
            hand_lm = res.multi_hand_landmarks[0]
            self.mp_draw.draw_landmarks(img, hand_lm, mp.solutions.hands.HAND_CONNECTIONS)
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm.landmark], dtype=np.float32)

            if mode == "static":
                label, conf, status = self.predictor.predict_static(coords)
                with self.lock:
                    self.hand_detected = True
                    self.latest_label = label
                    self.latest_conf = conf
                    self.latest_status = status
            elif mode == "dynamic":
                with self.lock:
                    self.hand_detected = True
                    if recording:
                        self.seq_landmarks.append(coords)
                        if len(self.seq_landmarks) >= DYNAMIC_SEQ_LEN:
                            seq_arr = np.stack(list(self.seq_landmarks), axis=0)
                            label, conf, status = self.predictor.predict_dynamic(seq_arr)
                            self.latest_label = label
                            self.latest_conf = conf
                            self.latest_status = status
                            self.recording = False

                # Vẽ đường di chuyển của đầu ngón trỏ lên khung hình
                with self.lock:
                    pts_copy = [c[8, :2] for c in list(self.seq_landmarks)]
                h, w, _ = img.shape
                px_pts = [(int(p[0] * w), int(p[1] * h)) for p in pts_copy]
                for i in range(1, len(px_pts)):
                    cv2.line(img, px_pts[i - 1], px_pts[i], (0, 215, 255), 3)
        else:
            with self.lock:
                self.hand_detected = False
                if mode == "static":
                    self.latest_label = None
                    self.latest_conf = 0.0
                    self.latest_status = "NO_HAND"

        with self.lock:
            lbl = self.latest_label if self.latest_label else "---"
            st_txt = self.latest_status
            conf_val = self.latest_conf
            tgt = f"Target: {self.target_code} | " if self.target_code else ""

        overlay = f"{tgt}Pred: {lbl} ({conf_val:.0%}) [{st_txt}]"
        cv2.rectangle(img, (8, 8), (620, 46), (25, 35, 50), -1)
        color = (80, 255, 140) if st_txt == "OK" else ((0, 215, 255) if st_txt in ("UNCERTAIN", "RECORDING") else (120, 180, 255))
        cv2.putText(img, overlay, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


def render_status_box(hand_detected: bool, label, conf: float, status: str, target_code: str = "") -> None:
    if status == "NO_MODEL":
        st.error("Loại ký hiệu này chưa có mô hình AI nào đang kích hoạt.")
    elif status == "RECORDING":
        st.info("Đang ghi chuỗi chuyển động bàn tay... Hãy thực hiện động tác dứt khoát.")
    elif not hand_detected and status in ("NO_HAND", "WAITING"):
        st.warning("Chưa phát hiện bàn tay. Hãy đưa bàn tay vào giữa khung hình nơi đủ ánh sáng.")
    elif status == "UNCERTAIN":
        st.warning(
            f"AI chưa chắc chắn: dự đoán gần nhất `{label}` ({conf:.0%} < ngưỡng {conf_threshold:.0%}). "
            "Hãy điều chỉnh góc tay rõ hơn."
        )
    elif status == "OK" and label:
        if target_code:
            if label == target_code:
                st.success(f"✅ **Chính xác!** AI nhận diện `{label}` với độ tin cậy **{conf:.0%}**.")
            else:
                st.error(f"❌ **Chưa chính xác.** Mục tiêu: `{target_code}` — AI nhận diện: `{label}` ({conf:.0%}).")
        else:
            st.success(f"🤟 AI nhận diện: **`{label}`** — Độ tin cậy: **{conf:.0%}**")


# ==================== CHỌN 1 TRONG 4 CHẾ ĐỘ ====================
mode_choice = st.radio(
    "Chọn chế độ thực hành / kiểm tra:",
    [
        "A. Luyện tập tự do",
        "B. Luyện tập theo bài học",
        "C. Kiểm tra ngẫu nhiên",
        "D. Kiểm tra theo cấp độ",
    ],
    horizontal=True,
)
st.divider()


# -------------------- CHẾ ĐỘ A: LUYỆN TẬP TỰ DO --------------------
if mode_choice == "A. Luyện tập tự do":
    avail_types = []
    if predictor.static_model is not None:
        avail_types.append("static")
    if predictor.dynamic_model is not None:
        avail_types.append("dynamic")

    free_type = st.selectbox(
        "Chọn nhóm ký hiệu muốn nhận diện tự do:",
        avail_types,
        format_func=lambda t: "Ký hiệu tĩnh (Static — giữ tay)" if t == "static" else "Ký hiệu động (Dynamic — 20 khung hình)",
    )

    tab_cam, tab_snap = st.tabs(["🎥 Camera thời gian thực (WebRTC)", "📸 Chụp ảnh dự phòng (Static)"])
    with tab_cam:
        ctx = webrtc_streamer(
            key="free-practice-cam",
            video_processor_factory=SignRecognitionProcessor,
            rtc_configuration=RTC_CONFIG,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            ctx.video_processor.configure(free_type, "", conf_threshold)
            if free_type == "dynamic":
                if st.button("🎬 Bắt đầu ghi 20 khung hình ký hiệu động", type="primary"):
                    ctx.video_processor.start_dynamic_recording()

            @st.fragment(run_every=1)
            def free_live_box():
                if not ctx.video_processor:
                    return
                hand_ok, lbl, conf, status, buf_len, is_rec = ctx.video_processor.get_state()
                if free_type == "dynamic" and is_rec:
                    st.progress(buf_len / DYNAMIC_SEQ_LEN, text=f"Đang thu: {buf_len}/{DYNAMIC_SEQ_LEN} khung hình")
                render_status_box(hand_ok, lbl, conf, status)
                if status == "OK" and lbl:
                    if st.button("Lưu lượt luyện tập này vào lịch sử", key="save_free_log"):
                        log_practice_event(user["id"], "free", lbl, conf)
                        st.toast(f"Đã lưu lượt thực hành `{lbl}`.")

            free_live_box()
        else:
            st.caption("Nhấn **START** trên khung camera để bật nhận diện thời gian thực.")

    with tab_snap:
        if free_type != "static":
            st.info("Chế độ chụp ảnh đơn chỉ áp dụng cho ký hiệu tĩnh (Static).")
        else:
            snap = st.camera_input("Chụp ảnh bàn tay", key="free_snap")
            if snap is not None:
                bgr = cv2.imdecode(np.asarray(bytearray(snap.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
                vec, _, annotated = extract_static_from_image(bgr)
                if vec is None:
                    st.warning("Không phát hiện bàn tay trong ảnh. Hãy thử chụp lại nơi đủ ánh sáng.")
                else:
                    lbl, conf, status = predictor.predict_static(vec)
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width=420)
                    render_status_box(True, lbl, conf, status)
                    if lbl:
                        log_practice_event(user["id"], "free", lbl, conf)


# -------------------- CHẾ ĐỘ B: LUYỆN TẬP THEO BÀI HỌC --------------------
elif mode_choice == "B. Luyện tập theo bài học":
    lessons = list_lessons()
    if not lessons:
        st.info("Chưa có bài học nào trong hệ thống.")
        st.stop()

    default_lid = st.session_state.get("practice_lesson_id")
    lesson_ids = [l["id"] for l in lessons]
    default_idx = lesson_ids.index(default_lid) if default_lid in lesson_ids else 0

    sel_lesson_idx = st.selectbox(
        "Chọn bài học:",
        range(len(lessons)),
        index=default_idx,
        format_func=lambda i: f"[{lessons[i]['code']}] {lessons[i]['title']} ({lessons[i]['level']})",
    )
    detail = get_lesson_detail(lessons[sel_lesson_idx]["id"])
    signs = detail["signs"] if detail else []

    if not signs:
        st.warning("Bài học này chưa được gắn ký hiệu nào.")
        st.stop()

    sel_sign_idx = st.selectbox(
        "Chọn ký hiệu mục tiêu cần thực hành:",
        range(len(signs)),
        format_func=lambda i: f"[{signs[i]['sign_code']}] {signs[i]['name']} ({signs[i]['sign_type']})",
    )
    target_sign = signs[sel_sign_idx]
    target_code = target_sign["sign_code"]
    target_type = target_sign["sign_type"]

    if target_code not in all_supported_codes:
        st.warning(
            f"Ký hiệu `{target_code}` chưa nằm trong tập lớp của mô hình AI đang kích hoạt. "
            "Admin cần bổ sung mẫu dữ liệu và huấn luyện lại mô hình để nhận diện ký hiệu này."
        )
        st.stop()

    c_info, c_cam = st.columns([1, 1.6], gap="large")
    with c_info:
        st.subheader(f"Mục tiêu: {target_sign['name']} (`{target_code}`)")
        st.write(f"**Loại:** {'Ký hiệu tĩnh' if target_type == 'static' else 'Ký hiệu động (20 khung hình)'}")
        st.write(f"**Hướng dẫn:** {target_sign['description']}")

    with c_cam:
        tab_live, tab_snap = st.tabs(["🎥 Camera thời gian thực", "📸 Chụp ảnh dự phòng"])
        with tab_live:
            ctx = webrtc_streamer(
                key="lesson-practice-cam",
                video_processor_factory=SignRecognitionProcessor,
                rtc_configuration=RTC_CONFIG,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
            if ctx.video_processor:
                ctx.video_processor.configure(target_type, target_code, conf_threshold)
                if target_type == "dynamic":
                    if st.button("🎬 Ghi 20 khung hình thực hiện ký hiệu", type="primary"):
                        ctx.video_processor.start_dynamic_recording()

                @st.fragment(run_every=1)
                def lesson_live_box():
                    if not ctx.video_processor:
                        return
                    hand_ok, lbl, conf, status, buf_len, is_rec = ctx.video_processor.get_state()
                    if target_type == "dynamic" and is_rec:
                        st.progress(buf_len / DYNAMIC_SEQ_LEN, text=f"Đang thu: {buf_len}/{DYNAMIC_SEQ_LEN} khung hình")
                    render_status_box(hand_ok, lbl, conf, status, target_code=target_code)
                    if status in ("OK", "UNCERTAIN") and lbl:
                        if st.button("Ghi nhận lượt thực hành này", key="save_lesson_practice"):
                            is_ok = (status == "OK") and (lbl == target_code)
                            log_practice_event(
                                user["id"],
                                "lesson",
                                lbl,
                                conf,
                                lesson_id=detail["id"],
                                sign_id=target_sign["id"],
                                expected_code=target_code,
                                is_correct=is_ok,
                            )
                            st.toast("Đã lưu kết quả thực hành vào lịch sử!")

                lesson_live_box()

        with tab_snap:
            if target_type != "static":
                st.info("Ký hiệu động cần ghi chuỗi 20 khung hình trên tab Camera thời gian thực.")
            else:
                snap = st.camera_input("Chụp ảnh cử chỉ tay", key=f"lesson_snap_{target_sign['id']}")
                if snap is not None:
                    bgr = cv2.imdecode(np.asarray(bytearray(snap.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
                    vec, _, annotated = extract_static_from_image(bgr)
                    if vec is None:
                        st.warning("Không phát hiện bàn tay trong ảnh.")
                    else:
                        lbl, conf, status = predictor.predict_static(vec)
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width=420)
                        render_status_box(True, lbl, conf, status, target_code=target_code)
                        is_ok = (status == "OK") and (lbl == target_code)
                        log_practice_event(
                            user["id"],
                            "lesson",
                            lbl or "UNKNOWN",
                            conf,
                            lesson_id=detail["id"],
                            sign_id=target_sign["id"],
                            expected_code=target_code,
                            is_correct=is_ok,
                        )


# -------------------- CHẾ ĐỘ C & D: KIỂM TRA NGẪU NHIÊN / THEO CẤP ĐỘ --------------------
else:
    is_level_mode = mode_choice == "D. Kiểm tra theo cấp độ"

    if "quiz_state" not in st.session_state:
        st.session_state["quiz_state"] = None
    if "last_quiz_report" not in st.session_state:
        st.session_state["last_quiz_report"] = None

    def advance_quiz(pred_code: str, conf: float, status: str) -> None:
        qs = st.session_state["quiz_state"]
        q = qs["questions"][qs["index"]]
        elapsed = round(max(0.5, time.time() - qs["q_start"]), 1)
        is_ok = (status == "OK") and (pred_code == q["sign_code"])

        qs["answers"].append(
            {
                "sign_id": q["sign_id"],
                "name": q["name"],
                "expected_code": q["sign_code"],
                "predicted_code": pred_code or "NONE",
                "confidence": conf,
                "is_correct": is_ok,
                "response_time_sec": elapsed,
            }
        )

        if qs["index"] + 1 < len(qs["questions"]):
            qs["index"] += 1
            qs["q_start"] = time.time()
        else:
            saved = submit_quiz_result(user["id"], qs["quiz_id"], qs["answers"])
            st.session_state["last_quiz_report"] = {
                "summary": saved,
                "answers": list(qs["answers"]),
            }
            st.session_state["quiz_state"] = None

    qs = st.session_state["quiz_state"]

    if qs is None:
        if st.session_state["last_quiz_report"]:
            rep = st.session_state["last_quiz_report"]
            s = rep["summary"]
            st.success(
                f"🎉 Hoàn thành bài kiểm tra! Kết quả: **{s['correct']}/{s['total']} câu đúng** "
                f"— Điểm số: **{s['score']}/10** (Mã kết quả #{s['result_id']})."
            )
            df_rep = pd.DataFrame(rep["answers"])
            df_rep["Kết quả"] = df_rep["is_correct"].map({True: "✅ Đúng", False: "❌ Sai"})
            st.dataframe(
                df_rep[["name", "expected_code", "predicted_code", "confidence", "response_time_sec", "Kết quả"]],
                use_container_width=True,
                hide_index=True,
            )
            if st.button("📊 Xem tiến độ & biểu đồ vừa cập nhật →", type="primary"):
                st.switch_page("pages/3_Phan_Tich_Du_Lieu.py")
            st.divider()

        st.subheader("Thiết lập bài kiểm tra mới")
        c1, c2 = st.columns(2)
        chosen_level = c1.selectbox("Chọn cấp độ kiểm tra", LESSON_LEVELS) if is_level_mode else None
        num_q = c2.slider("Số câu hỏi", min_value=3, max_value=min(10, max(3, len(all_supported_codes))), value=min(5, len(all_supported_codes)))

        if st.button("🚀 Bắt đầu bài kiểm tra", type="primary"):
            qid, q_list, msg = create_quiz_for_user(
                user_id=user["id"],
                quiz_mode="level" if is_level_mode else "random",
                num_questions=num_q,
                level=chosen_level,
                supported_codes=all_supported_codes,
            )
            if not qid:
                st.error(msg)
            else:
                st.session_state["quiz_state"] = {
                    "quiz_id": qid,
                    "questions": q_list,
                    "index": 0,
                    "answers": [],
                    "q_start": time.time(),
                }
                st.session_state["last_quiz_report"] = None
                st.rerun()
    else:
        idx = qs["index"]
        questions = qs["questions"]
        cur_q = questions[idx]

        st.progress(idx / len(questions), text=f"Câu hỏi {idx + 1} / {len(questions)}")

        left, right = st.columns([1, 1.6], gap="large")
        with left:
            st.subheader(f"Thực hiện: {cur_q['name']}")
            st.markdown(f"- **Mã ký hiệu:** `{cur_q['sign_code']}`")
            st.markdown(f"- **Cấp độ:** {cur_q['level']}")
            st.markdown(f"- **Loại:** {'Tĩnh (Static)' if cur_q['sign_type'] == 'static' else 'Động (Dynamic — 20 khung hình)'}")
            with st.expander("Xem gợi ý mô tả"):
                st.write(cur_q["description"] or "Không có mô tả thêm.")

            if st.button("Bỏ qua câu này (0 điểm)", use_container_width=True):
                advance_quiz("SKIPPED", 0.0, "SKIPPED")
                st.rerun()

            if st.button("Hủy bài kiểm tra", use_container_width=True):
                st.session_state["quiz_state"] = None
                st.rerun()

        with right:
            tab_live, tab_snap = st.tabs(["🎥 Camera thời gian thực", "📸 Chụp ảnh dự phòng"])
            with tab_live:
                ctx = webrtc_streamer(
                    key="quiz-cam",
                    video_processor_factory=SignRecognitionProcessor,
                    rtc_configuration=RTC_CONFIG,
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
                if ctx.video_processor:
                    ctx.video_processor.configure(cur_q["sign_type"], cur_q["sign_code"], conf_threshold)
                    if cur_q["sign_type"] == "dynamic":
                        if st.button("🎬 Bắt đầu ghi 20 khung hình", type="primary"):
                            ctx.video_processor.start_dynamic_recording()

                    @st.fragment(run_every=1)
                    def quiz_live_box():
                        if not ctx.video_processor:
                            return
                        hand_ok, lbl, conf, status, buf_len, is_rec = ctx.video_processor.get_state()
                        if cur_q["sign_type"] == "dynamic" and is_rec:
                            st.progress(buf_len / DYNAMIC_SEQ_LEN, text=f"Đang thu: {buf_len}/{DYNAMIC_SEQ_LEN} khung hình")
                        render_status_box(hand_ok, lbl, conf, status, target_code=cur_q["sign_code"])
                        if st.button("✅ Chốt câu trả lời này", key=f"submit_q_{idx}", type="primary"):
                            advance_quiz(lbl or "NO_HAND", conf, status)
                            st.rerun(scope="app")

                    quiz_live_box()

            with tab_snap:
                if cur_q["sign_type"] != "static":
                    st.info("Câu hỏi này là ký hiệu động, vui lòng thực hiện trên tab Camera thời gian thực.")
                else:
                    snap = st.camera_input("Chụp ảnh bàn tay", key=f"quiz_snap_{idx}")
                    if snap is not None:
                        bgr = cv2.imdecode(np.asarray(bytearray(snap.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
                        vec, _, annotated = extract_static_from_image(bgr)
                        if vec is None:
                            st.warning("Không phát hiện bàn tay trong ảnh. Hãy chụp lại.")
                        else:
                            lbl, conf, status = predictor.predict_static(vec)
                            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width=420)
                            render_status_box(True, lbl, conf, status, target_code=cur_q["sign_code"])
                            if st.button("✅ Xác nhận câu trả lời ảnh này", key=f"confirm_q_snap_{idx}", type="primary"):
                                advance_quiz(lbl or "UNKNOWN", conf, status)
                                st.rerun()