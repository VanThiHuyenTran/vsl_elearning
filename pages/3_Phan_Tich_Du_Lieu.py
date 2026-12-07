import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_nav import render_nav
from config import CUSTOM_CSS
from src.auth_service import require_login
from src.db import init_db
from src.services import get_admin_analytics, get_user_analytics

st.set_page_config(page_title="Phân Tích & Tiến Độ | SignLearn AI", page_icon="📊", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
init_db()
render_nav()

user = require_login()

st.title("📊 Tiến độ Học tập & Phân tích Dữ liệu")

if user["role"] == "admin":
    tab_user, tab_admin = st.tabs(["👤 Tiến độ cá nhân", "🏢 Thống kê toàn hệ thống (Admin)"])
else:
    tab_user = st.container()
    tab_admin = None

# ==================== PHẦN 1: TIẾN ĐỘ HỌC VIÊN ====================
with tab_user:
    data = get_user_analytics(user["id"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Bài học hoàn thành", f"{data['completed_lessons']} / {data['total_lessons']}")
    k2.metric("Ký hiệu đã thành thạo (>=80%)", data["learned_signs"])
    k3.metric("Tổng lượt thực hành / kiểm tra", f"{data['total_practices']} / {data['total_quizzes']}")
    k4.metric("Điểm kiểm tra TB / Độ chính xác", f"{data['avg_score']}/10 ({data['quiz_accuracy']}%)")

    st.divider()

    quiz_df = data["quiz_df"]
    practice_df = data["practice_df"]
    sign_stats_df = data["sign_stats_df"]
    review_df = data["review_df"]

    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Biểu đồ điểm kiểm tra theo thời gian")
        if quiz_df.empty:
            st.info("Chưa có dữ liệu kiểm tra. Hãy làm bài kiểm tra đầu tiên ở trang **Kiểm Tra Camera**.")
        else:
            fig_q = px.line(
                quiz_df,
                x="completed_at",
                y="score",
                markers=True,
                hover_data=["quiz_title", "correct_count", "total_questions"],
                title="Xu hướng điểm số các lần kiểm tra",
                labels={"completed_at": "Thời điểm hoàn thành", "score": "Điểm số (thang 10)"},
            )
            fig_q.update_yaxes(range=[0, 10.5])
            st.plotly_chart(fig_q, use_container_width=True)

    with c_right:
        st.subheader("Số lần thực hành theo ngày")
        if practice_df.empty:
            st.info("Chưa có lịch sử luyện tập qua camera.")
        else:
            daily = (
                practice_df.assign(day=pd.to_datetime(practice_df["practiced_at"]).dt.date)
                .groupby(["day", "mode"], as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )
            fig_p = px.bar(
                daily,
                x="day",
                y="count",
                color="mode",
                barmode="stack",
                title="Số lượt thực hành theo ngày và chế độ",
                labels={"day": "Ngày", "count": "Số lượt thực hành", "mode": "Chế độ"},
            )
            st.plotly_chart(fig_p, use_container_width=True)

    st.subheader("Tỷ lệ nhận diện đúng theo từng ký hiệu")
    if sign_stats_df.empty:
        st.info("Chưa có chi tiết câu hỏi kiểm tra để thống kê theo từng ký hiệu.")
    else:
        fig_s = px.bar(
            sign_stats_df.sort_values("accuracy_pct", ascending=True),
            x="accuracy_pct",
            y="sign_name",
            orientation="h",
            text="accuracy_pct",
            title="Độ chính xác trung bình theo từng ký hiệu đã kiểm tra",
            labels={"accuracy_pct": "Tỷ lệ đúng (%)", "sign_name": "Ký hiệu"},
        )
        fig_s.update_xaxes(range=[0, 108])
        st.plotly_chart(fig_s, use_container_width=True)

    st.subheader("🎯 Danh sách ký hiệu cần ôn tập (< 80% độ chính xác)")
    if review_df.empty:
        st.info("Chưa có ký hiệu nào dưới ngưỡng 80% (hoặc bạn chưa làm bài kiểm tra nào).")
    else:
        st.dataframe(
            review_df[["sign_code", "sign_name", "attempts", "correct", "accuracy_pct", "avg_time"]].rename(
                columns={
                    "sign_code": "Mã",
                    "sign_name": "Tên ký hiệu",
                    "attempts": "Số lần thi",
                    "correct": "Số lần đúng",
                    "accuracy_pct": "Tỷ lệ đúng (%)",
                    "avg_time": "Thời gian TB (giây)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("📋 Lịch sử các bài kiểm tra & thực hành gần đây"):
        if not quiz_df.empty:
            st.markdown("**Lịch sử bài kiểm tra**")
            st.dataframe(quiz_df.sort_values("completed_at", ascending=False), use_container_width=True, hide_index=True)
        if not practice_df.empty:
            st.markdown("**Lịch sử thực hành qua camera**")
            st.dataframe(practice_df.sort_values("practiced_at", ascending=False).head(50), use_container_width=True, hide_index=True)
        if quiz_df.empty and practice_df.empty:
            st.caption("Chưa có dữ liệu lịch sử.")


# ==================== PHẦN 2: THỐNG KÊ HỆ THỐNG (CHỈ ADMIN) ====================
if tab_admin is not None:
    with tab_admin:
        adm = get_admin_analytics()

        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Tổng người dùng", adm["total_users"])
        a2.metric("Tổng bài học", adm["total_lessons"])
        a3.metric("Tổng ký hiệu", adm["total_signs"])
        a4.metric("Lượt kiểm tra", adm["total_quizzes"])
        a5.metric("Tỷ lệ hoàn thành bài học", f"{adm['completion_rate']}%")

        st.divider()

        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Lượt học & kiểm tra theo thời gian")
            if adm["activity_df"].empty:
                st.info("Chưa có dữ liệu hoạt động học tập hoặc kiểm tra.")
            else:
                fig_act = px.bar(
                    adm["activity_df"],
                    x="date",
                    y="count",
                    color="type",
                    barmode="group",
                    title="Số lượt thực hành và kiểm tra theo ngày",
                    labels={"date": "Ngày", "count": "Số lượt", "type": "Loại hoạt động"},
                )
                st.plotly_chart(fig_act, use_container_width=True)

        with g2:
            st.subheader("Top bài học được truy cập nhiều nhất")
            top_l = adm["top_lessons_df"]
            if top_l.empty or top_l["views"].sum() == 0:
                st.info("Chưa ghi nhận lượt truy cập bài học nào.")
            else:
                fig_top = px.bar(
                    top_l[top_l["views"] > 0],
                    x="views",
                    y="title",
                    orientation="h",
                    title="Số lượt xem theo bài học",
                    labels={"views": "Lượt xem", "title": "Bài học"},
                )
                st.plotly_chart(fig_top, use_container_width=True)

        g3, g4 = st.columns(2)
        with g3:
            st.subheader("Phân bố số lượng mẫu dữ liệu AI theo từng ký hiệu")
            smp_df = adm["samples_df"]
            if smp_df.empty or smp_df["sample_count"].sum() == 0:
                st.info("Chưa có mẫu dữ liệu AI nào trong bảng `sign_samples`.")
            else:
                fig_smp = px.bar(
                    smp_df,
                    x="sign_code",
                    y="sample_count",
                    color="sign_type",
                    title="Số mẫu landmarks hợp lệ theo từng ký hiệu",
                    labels={"sign_code": "Mã ký hiệu", "sample_count": "Số mẫu", "sign_type": "Nhóm"},
                )
                st.plotly_chart(fig_smp, use_container_width=True)

        with g4:
            st.subheader("Ký hiệu thường bị nhận diện sai")
            w_df = adm["wrong_signs_df"]
            if w_df.empty:
                st.info("Chưa ghi nhận trường hợp nhận diện sai nào trong các bài kiểm tra.")
            else:
                fig_w = px.bar(
                    w_df.head(12),
                    x="error_rate_pct",
                    y="name",
                    orientation="h",
                    hover_data=["wrong_count", "total"],
                    title="Tỷ lệ nhận diện sai theo ký hiệu (%)",
                    labels={"error_rate_pct": "Tỷ lệ sai (%)", "name": "Ký hiệu"},
                )
                st.plotly_chart(fig_w, use_container_width=True)

        st.subheader("So sánh hiệu suất các phiên bản mô hình AI")
        m_df = adm["models_df"]
        if m_df.empty:
            st.info("Chưa có phiên bản mô hình AI nào được huấn luyện.")
        else:
            melted = m_df.melt(
                id_vars=["version_name", "model_type", "algorithm", "sample_count", "is_active"],
                value_vars=["accuracy", "f1_score"],
                var_name="metric",
                value_name="score_pct",
            )
            fig_m = px.bar(
                melted,
                x="version_name",
                y="score_pct",
                color="metric",
                barmode="group",
                hover_data=["model_type", "algorithm", "sample_count", "is_active"],
                title="So sánh Accuracy và F1-Score (%) giữa các phiên bản mô hình",
                labels={"version_name": "Phiên bản", "score_pct": "Điểm (%)", "metric": "Chỉ số"},
            )
            fig_m.update_yaxes(range=[0, 108])
            st.plotly_chart(fig_m, use_container_width=True)