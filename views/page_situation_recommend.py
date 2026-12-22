from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from src.data_loader import load_dataset, recommend_by_profile
from src.situation_analyzer import SITUATION_SPECS, analyze_situation
from src.ui_components import render_centered_header, render_recommendation_grid


def render_page() -> None:
    with st.spinner("데이터셋과 MediaPipe NLP 모델을 준비하고 있습니다..."):
        dataset = load_dataset()

    # Centered input section
    _, center_col, _ = st.columns([1, 2.6, 1])
    with center_col:
        render_centered_header(
            title="🧭 상황 기반 음악 추천",
            subtitle="지금 하고 있는 일이나 장소·시간대를 입력하면, MediaPipe 자연어 처리 모델이 상황을 파악해 딱 맞는 음악을 추천합니다.",
        )

        with st.form(key="situation_recommend_form", clear_on_submit=False):
            situation_text = st.text_area(
                "현재 상황이나 활동을 입력해 주세요 (한국어 · 영어 모두 지원)",
                placeholder="예: 밤에 고속도로를 달리며 야경 보면서 드라이브 중이에요.\n또는: 도서관에서 시험 공부에 집중해야 해요 / 헬스장에서 러닝 뛰고 있어요",
                height=115,
                key="situation_text_input",
            )
            top_n = st.number_input("원하는 추천 곡 수", min_value=1, max_value=50, value=10, step=1)

            btn_col1, btn_col2 = st.columns([3, 1])
            with btn_col1:
                submitted = st.form_submit_button(
                    "🔍 상황 분석 및 음악 추천받기",
                    type="primary",
                    use_container_width=True,
                )
            with btn_col2:
                cleared = st.form_submit_button("초기화", use_container_width=True)

        if cleared:
            st.session_state.pop("situation_last_text", None)
            st.rerun()

        if submitted:
            st.session_state["situation_last_text"] = situation_text.strip()
            st.session_state["situation_top_n"] = top_n

    # Results rendered directly below the centered input area
    active_text = st.session_state.get("situation_last_text", "")
    if not active_text:
        st.markdown("---")
        _, hint_col, _ = st.columns([1, 2.6, 1])
        with hint_col:
            st.info(
                "가운데 입력 칸에 현재 상황(예: 공부 중, 헬스장 운동, 비 오는 날 카페, 퇴근길 지하철, 잠들기 전 등)을 적고 "
                "'상황 분석 및 음악 추천받기'를 눌러 주세요."
            )
        return

    st.markdown("---")
    with st.spinner("MediaPipe 자연어 처리 모델로 상황을 분석하고 있습니다..."):
        analysis = analyze_situation(active_text)

    primary = analysis.primary_situation

    st.markdown(
        f"""
        <div class="emotion-banner">
            <div style="font-size:0.82rem; color:#9CA3AF; margin-bottom:0.25rem;">
                MediaPipe NLP 상황 분석 결과 · 적합도 {analysis.situation_scores[primary.key] * 100:.1f}%
            </div>
            <div style="font-size:1.35rem; font-weight:800; color:#F9FAFB;">
                {primary.emoji} 파악된 현재 상황: {html.escape(primary.label_ko)}
            </div>
            <div style="font-size:0.93rem; color:#D1D5DB; margin-top:0.3rem;">
                {html.escape(primary.description_ko)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("상황 분포 및 목표 오디오 특성 자세히 보기", expanded=False):
        dist_df = pd.DataFrame(
            [
                {
                    "상황": f"{SITUATION_SPECS[k].emoji} {SITUATION_SPECS[k].label_ko}",
                    "적합도 (%)": round(v * 100, 1),
                }
                for k, v in sorted(
                    analysis.situation_scores.items(), key=lambda x: x[1], reverse=True
                )
            ]
        )
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.bar_chart(dist_df.set_index("상황"), horizontal=True, height=260)
        with c2:
            tp = analysis.target_profile
            st.markdown("**목표 음악 특성 (Target Audio Profile)**")
            st.metric("에너지 (Energy)", f"{tp['energy'] * 100:.0f}%")
            st.metric("리듬감 (Danceability)", f"{tp['danceability'] * 100:.0f}%")
            st.metric("악기 중심 (Instrumentalness)", f"{tp['instrumentalness'] * 100:.0f}%")
            st.metric("평균 템포 (Tempo)", f"{tp['tempo']:.0f} BPM")

    context = active_text
    if submitted or st.session_state.get("situation_recommendation_context") != context:
        history = st.session_state.setdefault("situation_recommendation_history", {})
        previous_batches = history.get(context, [])
        excluded_ids = {track_id for batch in previous_batches for track_id in batch}
        recs = recommend_by_profile(
            dataset=dataset,
            target_profile=analysis.target_profile,
            genre_weights=analysis.target_genres,
            top_n=int(st.session_state.get("situation_top_n", 10)),
            exclude_track_ids=excluded_ids,
        )
        previous_batches.append(recs["track_id"].astype(str).tolist())
        history[context] = previous_batches[-3:]
        st.session_state["situation_recommendation_context"] = context
        st.session_state["situation_recommendations"] = recs
    else:
        recs = st.session_state.get("situation_recommendations")
    render_recommendation_grid(
        recs,
        section_title=f"{primary.emoji} '{primary.label_ko}' 상황에 어울리는 추천 음악",
    )
