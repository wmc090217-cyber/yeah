from __future__ import annotations

import html
import streamlit as st

from src.data_loader import (
    load_dataset,
    recommend_by_tracks,
    search_matching_tracks,
)
from src.ui_components import render_centered_header, render_recommendation_grid

_SEARCH_MODE_OPTIONS = {
    "🎵 음악 제목으로 검색": "track",
    "🎤 아티스트 이름으로 검색": "artist",
}

_SEARCH_PROMPTS = {
    "track": (
        "음악 제목만 입력하세요 (아티스트 이름은 입력하지 마세요)",
        "예: Dynamite, After LIKE, Comedy, Shape of You",
    ),
    "artist": (
        "아티스트 이름만 입력하세요 (음악 제목은 입력하지 마세요)",
        "예: BTS, IVE, Gen Hoshino, Coldplay, Taylor Swift",
    ),
}


def render_page() -> None:
    with st.spinner("Spotify 트랙 데이터셋을 준비하고 있습니다..."):
        dataset = load_dataset()

    # Centered input section
    _, center_col, _ = st.columns([1, 2.6, 1])
    with center_col:
        render_centered_header(
            title="🎵 현재 듣는 음악 기반 추천",
            subtitle="검색 기준을 선택한 뒤 음악 제목 또는 아티스트 이름 중 해당하는 정보만 입력하면, 오디오 특성이 비슷한 트랙을 추천해 드립니다.",
        )

        selected_mode_label = st.radio(
            "무엇을 입력할지 선택하세요",
            options=list(_SEARCH_MODE_OPTIONS.keys()),
            horizontal=True,
            key="track_search_mode_radio",
            help="음악 제목으로 검색할지, 아티스트 이름으로 검색할지 먼저 선택해 주세요.",
        )
        search_by = _SEARCH_MODE_OPTIONS[selected_mode_label]
        input_label, input_placeholder = _SEARCH_PROMPTS[search_by]

        with st.form(key="track_recommend_form", clear_on_submit=False):
            query = st.text_input(
                input_label,
                placeholder=input_placeholder,
                key="track_query_input",
            )
            opt_col1, opt_col2 = st.columns([1, 1])
            with opt_col1:
                top_n = st.number_input("원하는 추천 곡 수", min_value=1, max_value=50, value=10, step=1)
            with opt_col2:
                all_genres = ["전체"] + sorted(dataset.df["track_genre"].unique().tolist())
                genre_filter = st.selectbox("장르 필터 (선택)", options=all_genres, index=0)

            btn_col1, btn_col2 = st.columns([3, 1])
            with btn_col1:
                submitted = st.form_submit_button(
                    "🔍 비슷한 음악 추천받기",
                    type="primary",
                    use_container_width=True,
                )
            with btn_col2:
                cleared = st.form_submit_button("초기화", use_container_width=True)

        if cleared:
            st.session_state.pop("track_last_query", None)
            st.session_state.pop("track_last_search_by", None)
            st.rerun()

        if submitted:
            st.session_state["track_last_query"] = query.strip()
            st.session_state["track_last_search_by"] = search_by
            st.session_state["track_top_n"] = top_n
            st.session_state["track_genre_filter"] = genre_filter

    # Results rendered directly below the centered input area
    active_query = st.session_state.get("track_last_query", "")
    active_search_by = st.session_state.get("track_last_search_by", search_by)
    if not active_query:
        st.markdown("---")
        _, hint_col, _ = st.columns([1, 2.6, 1])
        with hint_col:
            st.info(
                "위에서 **음악 제목으로 검색** 또는 **아티스트 이름으로 검색**을 선택하면 입력 칸의 안내가 바뀝니다. "
                "선택한 종류에 맞는 정보만 입력하고 '비슷한 음악 추천받기'를 눌러 주세요."
            )
        return

    st.markdown("---")
    matched_indices, unmatched_terms = search_matching_tracks(
        dataset, active_query, search_by=active_search_by
    )

    mode_ko = {"track": "음악 제목", "artist": "아티스트 이름"}[active_search_by]
    if not matched_indices:
        _, warn_col, _ = st.columns([1, 2.6, 1])
        with warn_col:
            st.warning(
                f"선택하신 '{mode_ko}' 기준으로 '{active_query}'와 일치하는 트랙을 로컬 Spotify 데이터셋(89,740곡)에서 찾지 못했습니다. "
                "입력 기준이 맞는지 확인하시거나 영문 원제/아티스트명으로 다시 검색해 보세요."
            )
        return

    if unmatched_terms:
        st.caption(f"일부 검색어는 {mode_ko} 기준에서 찾지 못해 제외되었습니다: {', '.join(unmatched_terms)}")

    # Show matched reference tracks
    seed_chips_html = "".join(
        f'<span class="seed-chip">🎧 <b>{html.escape(str(dataset.df.at[i, "track_name"]))}</b> — '
        f'{html.escape(str(dataset.df.at[i, "artists_display"]))} '
        f'({html.escape(str(dataset.df.at[i, "track_genre"]))})</span>'
        for i in matched_indices
    )
    st.markdown(
        f"**{mode_ko} 기준으로 분석한 현재 재생 트랙 ({len(matched_indices)}곡):**<br>{seed_chips_html}",
        unsafe_allow_html=True,
    )
    st.markdown("")

    recs = recommend_by_tracks(
        dataset=dataset,
        seed_indices=matched_indices,
        top_n=int(st.session_state.get("track_top_n", 10)),
        genre_filter=st.session_state.get("track_genre_filter", "전체"),
    )
    render_recommendation_grid(recs, section_title="🎶 취향 맞춤 추천 음악")
