from __future__ import annotations

import html
import pandas as pd
import streamlit as st


def inject_global_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1120px;
        }
        .hero-header {
            text-align: center;
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin-bottom: 0.35rem;
            color: #F9FAFB;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            color: #9CA3AF;
            margin-bottom: 0.7rem;
            line-height: 1.5;
        }
        .privacy-pill {
            display: inline-block;
            background: rgba(29, 185, 84, 0.12);
            border: 1px solid rgba(29, 185, 84, 0.35);
            color: #6EE7B7;
            font-size: 0.80rem;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            margin-bottom: 0.8rem;
        }
        .track-card {
            background: #181B24;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
            transition: border-color 0.18s ease, transform 0.18s ease;
        }
        .track-card:hover {
            border-color: rgba(29, 185, 84, 0.55);
            transform: translateY(-1px);
        }
        .track-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 0.75rem;
        }
        .track-rank {
            font-size: 0.78rem;
            font-weight: 700;
            color: #1DB954;
            margin-bottom: 0.2rem;
        }
        .track-title {
            font-size: 1.06rem;
            font-weight: 700;
            color: #F9FAFB;
            line-height: 1.3;
        }
        .track-artist {
            font-size: 0.88rem;
            color: #D1D5DB;
            margin-top: 0.18rem;
        }
        .track-album {
            font-size: 0.79rem;
            color: #9CA3AF;
            margin-top: 0.12rem;
        }
        .match-badge {
            background: rgba(29, 185, 84, 0.16);
            color: #4ADE80;
            border: 1px solid rgba(29, 185, 84, 0.35);
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.22rem 0.62rem;
            white-space: nowrap;
        }
        .track-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin-top: 0.72rem;
            align-items: center;
        }
        .meta-chip {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.08);
            color: #CBD5E1;
            border-radius: 8px;
            font-size: 0.75rem;
            padding: 0.18rem 0.5rem;
        }
        .genre-chip {
            background: rgba(99, 102, 241, 0.15);
            border: 1px solid rgba(129, 140, 248, 0.3);
            color: #C7D2FE;
            border-radius: 8px;
            font-size: 0.75rem;
            padding: 0.18rem 0.52rem;
        }
        .spotify-link {
            margin-left: auto;
            font-size: 0.78rem;
            font-weight: 600;
            color: #1DB954 !important;
            text-decoration: none;
        }
        .spotify-link:hover {
            text-decoration: underline;
        }
        .emotion-banner {
            background: linear-gradient(135deg, rgba(29,185,84,0.14), rgba(59,130,246,0.12));
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 14px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 1rem;
        }
        .seed-chip {
            display: inline-block;
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 10px;
            padding: 0.35rem 0.72rem;
            margin: 0.2rem 0.3rem 0.2rem 0;
            font-size: 0.85rem;
            color: #E5E7EB;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_centered_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="privacy-pill">🔒 개인정보 비수집 · 입력 내용은 저장되거나 외부로 전송되지 않습니다</div>
            <div class="hero-title">{html.escape(title)}</div>
            <div class="hero-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_duration(ms: float) -> str:
    total_sec = max(0, int(round(ms / 1000)))
    minutes, seconds = divmod(total_sec, 60)
    return f"{minutes}:{seconds:02d}"


def render_recommendation_grid(recs: pd.DataFrame, section_title: str) -> None:
    st.markdown(f"### {section_title}")
    if recs.empty:
        st.info("조건에 맞는 추천 곡을 찾지 못했습니다. 다른 검색어나 표현으로 시도해 보세요.")
        return

    cols = st.columns(2, gap="medium")
    for idx, row in recs.iterrows():
        col = cols[idx % 2]
        rank = idx + 1
        title = html.escape(str(row["track_name"]))
        artist = html.escape(str(row["artists_display"]))
        album = html.escape(str(row["album_name"]))
        genre = html.escape(str(row["track_genre"]))
        track_id = html.escape(str(row["track_id"]))
        sim_pct = float(row["similarity_pct"])
        energy = int(round(float(row["energy"]) * 100))
        valence = int(round(float(row["valence"]) * 100))
        tempo = int(round(float(row["tempo"])))
        duration = _format_duration(float(row["duration_ms"]))
        spotify_url = f"https://open.spotify.com/track/{track_id}"

        card_html = f"""
        <div class="track-card">
            <div class="track-top">
                <div>
                    <div class="track-rank">#{rank} 추천 트랙</div>
                    <div class="track-title">{title}</div>
                    <div class="track-artist">{artist}</div>
                    <div class="track-album">앨범: {album} · {duration}</div>
                </div>
                <div class="match-badge">적합도 {sim_pct:.1f}%</div>
            </div>
            <div class="track-meta">
                <span class="genre-chip">{genre}</span>
                <span class="meta-chip">에너지 {energy}%</span>
                <span class="meta-chip">밝기 {valence}%</span>
                <span class="meta-chip">{tempo} BPM</span>
                <a class="spotify-link" href="{spotify_url}" target="_blank" rel="noopener noreferrer">Spotify 열기 ↗</a>
            </div>
        </div>
        """
        with col:
            st.markdown(card_html, unsafe_allow_html=True)
