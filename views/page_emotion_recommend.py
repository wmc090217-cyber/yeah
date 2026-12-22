from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from src.data_loader import load_dataset, recommend_by_emotion_profile
from src.emotion_analyzer import EMOTION_SPECS, analyze_emotion
from src.ui_components import render_centered_header, render_recommendation_grid


def render_page() -> None:
    with st.spinner("데이터셋과 MediaPipe NLP 모델을 준비하고 있습니다..."):
        dataset = load_dataset()

    # Centered input section
    _, center_col, _ = st.columns([1, 2.6, 1])
    with center_col:
        render_centered_header(
            title="💭 감정 기반 음악 추천",
            subtitle="지금 느끼는 기분이나 상황을 자유롭게 적어주세요. MediaPipe 자연어 처리 모델이 감정을 파악해 어울리는 음악을 추천합니다.",
        )

        with st.form(key="emotion_recommend_form", clear_on_submit=False):
            emotion_text = st.text_area(
                "현재 감정이나 상황을 입력해 주세요 (한국어 · 영어 모두 지원)",
                placeholder="예: 오늘 하루가 너무 지치고 우울해서 따뜻한 위로가 필요해요.\n또는: 시험 끝나서 너무 신나고 에너지 넘치는 노래 듣고 싶어!",
                height=115,
                key="emotion_text_input",
            )
            opt_col1, opt_col2 = st.columns([1.4, 1])
            with opt_col1:
                rec_mode_label = st.radio(
                    "추천 방향",
                    options=["현재 감정에 어울리는 음악", "기분 전환이 되는 음악"],
                    horizontal=True,
                )
            with opt_col2:
                top_n = st.number_input("원하는 추천 곡 수", min_value=1, max_value=50, value=10, step=1)

            btn_col1, btn_col2 = st.columns([3, 1])
            with btn_col1:
                submitted = st.form_submit_button(
                    "🧠 감정 분석 및 음악 추천받기",
                    type="primary",
                    use_container_width=True,
                )
            with btn_col2:
                cleared = st.form_submit_button("초기화", use_container_width=True)

        if cleared:
            st.session_state.pop("emotion_last_text", None)
            st.rerun()

        if submitted:
            st.session_state["emotion_last_text"] = emotion_text.strip()
            st.session_state["emotion_mode"] = (
                "uplift" if rec_mode_label == "기분 전환이 되는 음악" else "match"
            )
            st.session_state["emotion_top_n"] = top_n

    # Results rendered directly below the centered input area
    active_text = st.session_state.get("emotion_last_text", "")
    if not active_text:
        st.markdown("---")
        _, hint_col, _ = st.columns([1, 2.6, 1])
        with hint_col:
            st.info(
                "가운데 입력 칸에 지금의 감정이나 상황을 문장으로 입력하고 "
                "'감정 분석 및 음악 추천받기'를 눌러 주세요."
            )
        return

    st.markdown("---")
    mode = st.session_state.get("emotion_mode", "match")

    with st.spinner("MediaPipe 자연어 처리 모델로 감정을 분석하고 있습니다..."):
        analysis = analyze_emotion(active_text, mode=mode)

    primary = analysis.primary_emotion
    sentiment_ko = "긍정(Positive)" if analysis.sentiment_label == "positive" else "부정(Negative)"

    mode_note = (
        " · 기분 전환 모드로 밝고 편안한 음악 쪽으로 가중치를 조정했습니다."
        if mode == "uplift" and primary.key in ("sadness", "anger")
        else ""
    )

    st.markdown(
        f"""
        <div class="emotion-banner">
            <div style="font-size:0.82rem; color:#9CA3AF; margin-bottom:0.25rem;">
                MediaPipe NLP 분석 결과 · 문장 정서 극성: <b>{sentiment_ko}</b> ({analysis.sentiment_confidence * 100:.1f}%)
            </div>
            <div style="font-size:1.35rem; font-weight:800; color:#F9FAFB;">
                {primary.emoji} 감지된 주된 감정: {html.escape(primary.label_ko)}
            </div>
            <div style="font-size:0.93rem; color:#D1D5DB; margin-top:0.3rem;">
                {html.escape(primary.description_ko)}{html.escape(mode_note)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("감정 분포 및 목표 오디오 특성 자세히 보기", expanded=False):
        dist_df = pd.DataFrame(
            [
                {
                    "감정": f"{EMOTION_SPECS[k].emoji} {EMOTION_SPECS[k].label_ko}",
                    "비율 (%)": round(v * 100, 1),
                }
                for k, v in sorted(
                    analysis.emotion_scores.items(), key=lambda x: x[1], reverse=True
                )
            ]
        )
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.bar_chart(dist_df.set_index("감정"), horizontal=True, height=230)
        with c2:
            tp = analysis.target_profile
            st.markdown("**목표 음악 특성 (Target Audio Profile)**")
            st.metric("밝기 (Valence)", f"{tp['valence'] * 100:.0f}%")
            st.metric("에너지 (Energy)", f"{tp['energy'] * 100:.0f}%")
            st.metric("어쿠스틱함 (Acousticness)", f"{tp['acousticness'] * 100:.0f}%")
            st.metric("평균 템포 (Tempo)", f"{tp['tempo']:.0f} BPM")

    context = (active_text, mode)
    if submitted or st.session_state.get("emotion_recommendation_context") != context:
        history = st.session_state.setdefault("emotion_recommendation_history", {})
        previous_batches = history.get(context, [])
        excluded_ids = {track_id for batch in previous_batches for track_id in batch}
        recs = recommend_by_emotion_profile(
            dataset=dataset,
            target_profile=analysis.target_profile,
            genre_weights=analysis.target_genres,
            top_n=int(st.session_state.get("emotion_top_n", 10)),
            exclude_track_ids=excluded_ids,
        )
        previous_batches.append(recs["track_id"].astype(str).tolist())
        history[context] = previous_batches[-3:]
        st.session_state["emotion_recommendation_context"] = context
        st.session_state["emotion_recommendations"] = recs
    else:
        recs = st.session_state.get("emotion_recommendations")
    render_recommendation_grid(
        recs,
        section_title=f"{primary.emoji} '{primary.label_ko}' 감정을 위한 추천 음악",
    )
