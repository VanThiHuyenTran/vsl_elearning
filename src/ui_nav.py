import streamlit as st


def render_nav() -> None:
    st.sidebar.page_link("app.py", label="TRANG CHỦ", icon="🏠")
    st.sidebar.page_link("pages/1_Hoc_Ky_Hieu.py", label="Học Ký Hiệu", icon="📚")
    st.sidebar.page_link("pages/2_Kiem_Tra_Camera.py", label="Thực Hành & Kiểm Tra", icon="📷")
    st.sidebar.page_link("pages/3_Phan_Tich_Du_Lieu.py", label="Phân Tích Dữ Liệu", icon="📊")
    st.sidebar.page_link("pages/4_Quan_Ly_Bai_Hoc.py", label="Quản Trị Hệ Thống", icon="🛠️")
    st.sidebar.divider()
