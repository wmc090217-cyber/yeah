from __future__ import annotations

import streamlit as st

from src.ui_components import inject_global_styles
from views import (
    page_emotion_recommend,
    page_situation_recommend,
    page_track_recommend,
)

st.set_page_config(
    page_title="Mood & Situation Music Recommender",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()


def _page_track() -> None:
    page_track_recommend.render_page()


def _page_emotion() -> None:
    page_emotion_recommend.render_page()


def _page_situation() -> None:
    page_situation_recommend.render_page()


nav = st.navigation(
    [
        st.Page(
            _page_track,
            title="현재 듣는 음악 추천",
            icon="🎵",
            default=True,
        ),
        st.Page(
            _page_emotion,
            title="감정 기반 음악 추천",
            icon="💭",
        ),
        st.Page(
            _page_situation,
            title="상황 기반 음악 추천",
            icon="🧭",
        ),
    ]
)

with st.sidebar:
    st.markdown("## 🎧 AI 음악 추천기")
    st.caption("로컬 Spotify 트랙 데이터셋 & MediaPipe NLP 기반")
    st.divider()
    st.markdown(
        """
        **🔒 개인정보 보호 원칙**
        - 이름·계정·쿠키 등 개인정보를 수집하지 않습니다.
        - 입력한 곡명과 감정·상황 문장은 파일/DB에 저장되거나 외부 서버로 전송되지 않습니다.
        - 모든 추천 연산과 MediaPipe 추론은 로컬 메모리에서만 즉시 처리됩니다.
        """
    )
    st.divider()
    st.markdown(
        """
        **⚙️ 사용 기술**
        - **UI**: Streamlit
        - **감정 분석**: MediaPipe (`TextClassifier` + `TextEmbedder`)
        - **데이터셋**: `spotify-tracks-dataset.csv`
        """
    )

nav.run()
