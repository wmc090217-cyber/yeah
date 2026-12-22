from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "spotify-tracks-dataset.csv"

AUDIO_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness",
]

EMOTION_FEATURES = [
    "valence",
    "energy",
    "danceability",
    "acousticness",
    "instrumentalness",
    "tempo",
]


@dataclass
class MusicDataset:
    """In-memory indexed representation of the Spotify tracks dataset."""

    df: pd.DataFrame
    feature_matrix_unit: np.ndarray
    feature_means: np.ndarray
    feature_stds: np.ndarray
    emotion_matrix_norm: np.ndarray
    emotion_means: np.ndarray
    emotion_stds: np.ndarray
    search_titles: list[str]
    search_artists: list[str]
    search_combined: list[str]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


@st.cache_resource(show_spinner=False)
def load_dataset(csv_path: str | Path = DATASET_PATH) -> MusicDataset:
    """Load, clean, deduplicate, and vectorize the local Spotify tracks CSV."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["track_name", "artists"]).copy()

    genres_map = (
        df.groupby("track_id")["track_genre"]
        .apply(lambda s: ", ".join(dict.fromkeys(str(x) for x in s)))
        .to_dict()
    )

    df = (
        df.sort_values("popularity", ascending=False)
        .drop_duplicates(subset=["track_id"], keep="first")
        .reset_index(drop=True)
    )
    df["all_genres"] = df["track_id"].map(genres_map)
    df["artists_display"] = df["artists"].astype(str).str.replace(";", ", ", regex=False)

    X = df[AUDIO_FEATURES].to_numpy(dtype=np.float32)
    feature_means = X.mean(axis=0)
    feature_stds = X.std(axis=0) + 1e-8
    X_norm = (X - feature_means) / feature_stds
    X_unit = X_norm / (np.linalg.norm(X_norm, axis=1, keepdims=True) + 1e-8)

    E = df[EMOTION_FEATURES].to_numpy(dtype=np.float32)
    emotion_means = E.mean(axis=0)
    emotion_stds = E.std(axis=0) + 1e-8
    E_norm = (E - emotion_means) / emotion_stds

    search_titles = [_normalize_text(str(t)) for t in df["track_name"]]
    search_artists = [_normalize_text(str(a).replace(";", " ")) for a in df["artists"]]
    search_combined = [f"{a} {t}".strip() for a, t in zip(search_artists, search_titles)]

    return MusicDataset(
        df=df,
        feature_matrix_unit=X_unit,
        feature_means=feature_means,
        feature_stds=feature_stds,
        emotion_matrix_norm=E_norm,
        emotion_means=emotion_means,
        emotion_stds=emotion_stds,
        search_titles=search_titles,
        search_artists=search_artists,
        search_combined=search_combined,
    )


def _split_queries(raw_query: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[,;\n]+", raw_query) if p.strip()]
    return parts[:5]


def search_matching_tracks(
    dataset: MusicDataset,
    raw_query: str,
    search_by: str = "both",
    max_matches_per_term: int = 3,
) -> tuple[list[int], list[str]]:
    """Find best matching track indices for a user-entered song/artist query.

    Args:
        dataset: Loaded MusicDataset.
        raw_query: Comma/newline-separated search terms.
        search_by: "track" (song title only), "artist" (artist name only), or "both".
        max_matches_per_term: Max seed tracks selected per search term.

    Returns:
        (matched_indices, unmatched_terms).
    """
    terms = _split_queries(raw_query)
    if not terms:
        return [], []

    df = dataset.df
    popularities = df["popularity"].to_numpy(dtype=np.float32)
    matched_indices: list[int] = []
    unmatched_terms: list[str] = []

    for term in terms:
        # Handle "Artist - Title" or "Title - Artist" smoothly in combined mode
        cleaned = _normalize_text(term.replace(" - ", " ").replace(" — ", " "))
        if not cleaned:
            continue

        tokens = cleaned.split()
        candidates: list[tuple[float, int]] = []

        for idx, (title_norm, artist_norm, combined_norm) in enumerate(
            zip(dataset.search_titles, dataset.search_artists, dataset.search_combined)
        ):
            score = 0.0
            if search_by == "track":
                if cleaned == title_norm:
                    score = 1.0
                elif cleaned in title_norm:
                    score = 0.88
                elif all(tok in title_norm for tok in tokens):
                    score = 0.78
            elif search_by == "artist":
                artist_parts = [p.strip() for p in str(df.at[idx, "artists"]).split(";")]
                artist_parts_norm = [_normalize_text(p) for p in artist_parts]
                if cleaned in artist_parts_norm or cleaned == artist_norm:
                    score = 1.0
                elif cleaned in artist_norm:
                    score = 0.86
                elif all(tok in artist_norm for tok in tokens):
                    score = 0.76
            else:
                if cleaned == title_norm or cleaned == artist_norm:
                    score = 1.0
                elif cleaned in title_norm:
                    score = 0.88
                elif cleaned in artist_norm:
                    score = 0.82
                elif all(tok in combined_norm for tok in tokens):
                    score = 0.76

            if score > 0.0:
                pop_bonus = float(popularities[idx]) * 0.002
                candidates.append((score + pop_bonus, idx))

        # Fuzzy fallback only when no direct substring/token match was found
        if not candidates and len(cleaned) >= 2:
            for idx, (title_norm, artist_norm) in enumerate(
                zip(dataset.search_titles, dataset.search_artists)
            ):
                if popularities[idx] < 15:
                    continue
                if search_by == "track":
                    best_sim = SequenceMatcher(None, cleaned, title_norm).ratio()
                elif search_by == "artist":
                    best_sim = SequenceMatcher(None, cleaned, artist_norm).ratio()
                else:
                    sim_t = SequenceMatcher(None, cleaned, title_norm).ratio()
                    sim_a = SequenceMatcher(None, cleaned, artist_norm).ratio()
                    best_sim = max(sim_t, sim_a)
                if best_sim >= 0.72:
                    candidates.append((best_sim + float(popularities[idx]) * 0.001, idx))

        if not candidates:
            unmatched_terms.append(term)
            continue

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_base_score = candidates[0][0]
        # If an exact title/artist match exists, don't dilute with loose substring/token hits
        if best_base_score >= 0.98:
            candidates = [c for c in candidates if c[0] >= 0.98]
            if search_by == "artist":
                term_limit = max(max_matches_per_term, 4)
            elif search_by == "track":
                term_limit = 1
            else:
                term_limit = (
                    1
                    if any(dataset.search_titles[c[1]] == cleaned for c in candidates)
                    else max_matches_per_term
                )
        else:
            term_limit = 4 if search_by == "artist" else max_matches_per_term

        picked = 0
        seen_names: set[tuple[str, str]] = set()
        for _, idx in candidates:
            key = (str(df.at[idx, "track_name"]).lower(), str(df.at[idx, "artists"]).lower())
            if idx in matched_indices or key in seen_names:
                continue
            matched_indices.append(idx)
            seen_names.add(key)
            picked += 1
            if picked >= term_limit:
                break

    return matched_indices, unmatched_terms


def _select_diverse_top(
    df: pd.DataFrame,
    scores: np.ndarray,
    top_n: int,
    exclude_indices: Iterable[int] = (),
    max_per_artist: int = 2,
    vary_results: bool = False,
) -> pd.DataFrame:
    excluded = set(exclude_indices)
    excluded_keys = {
        (str(df.at[i, "track_name"]).lower(), str(df.at[i, "artists"]).lower())
        for i in excluded
    }

    ranked_indices = np.argsort(-scores)
    if vary_results:
        # Sample from a high-scoring shortlist so repeated mood/situation queries
        # can offer fresh tracks without drifting far from the best matches.
        pool_size = min(len(ranked_indices), max(top_n * 4, top_n + 20))
        sample_size = min(pool_size, max(top_n * 2, top_n + 10))
        shortlist = ranked_indices[:pool_size]
        sampled = np.random.default_rng().choice(shortlist, size=sample_size, replace=False)
        sampled = sampled[np.argsort(-scores[sampled])]
        sampled_set = set(int(i) for i in sampled)
        ranked_indices = np.concatenate(
            [sampled, np.array([i for i in ranked_indices if int(i) not in sampled_set])]
        )
    chosen_rows: list[int] = []
    chosen_scores: list[float] = []
    seen_tracks: set[tuple[str, str]] = set(excluded_keys)
    artist_counts: dict[str, int] = {}

    for idx in ranked_indices:
        idx_int = int(idx)
        if idx_int in excluded:
            continue

        track_key = (
            str(df.at[idx_int, "track_name"]).lower(),
            str(df.at[idx_int, "artists"]).lower(),
        )
        if track_key in seen_tracks:
            continue

        primary_artist = str(df.at[idx_int, "artists"]).split(";")[0].strip().lower()
        if artist_counts.get(primary_artist, 0) >= max_per_artist:
            continue

        seen_tracks.add(track_key)
        artist_counts[primary_artist] = artist_counts.get(primary_artist, 0) + 1
        chosen_rows.append(idx_int)
        chosen_scores.append(float(scores[idx_int]))
        if len(chosen_rows) >= top_n:
            break

    result = df.iloc[chosen_rows].copy()
    result["match_score"] = chosen_scores
    result["_row_idx"] = chosen_rows
    return result.reset_index(drop=True)


def recommend_by_tracks(
    dataset: MusicDataset,
    seed_indices: list[int],
    top_n: int = 10,
    genre_filter: str | None = None,
) -> pd.DataFrame:
    """Recommend tracks similar in audio features and genre to the seed tracks."""
    df = dataset.df
    seed_vec = dataset.feature_matrix_unit[seed_indices].mean(axis=0)
    seed_vec = seed_vec / (np.linalg.norm(seed_vec) + 1e-8)

    cosine_sims = dataset.feature_matrix_unit @ seed_vec

    seed_genres: set[str] = set()
    for idx in seed_indices:
        seed_genres.update(g.strip() for g in str(df.at[idx, "all_genres"]).split(","))

    genre_bonus = np.array(
        [
            0.08 if any(g.strip() in seed_genres for g in str(gs).split(",")) else 0.0
            for gs in df["all_genres"]
        ],
        dtype=np.float32,
    )
    popularity_bonus = (df["popularity"].to_numpy(dtype=np.float32) / 100.0) * 0.04

    total_scores = cosine_sims + genre_bonus + popularity_bonus

    if genre_filter and genre_filter != "전체":
        mask = df["all_genres"].str.contains(re.escape(genre_filter), case=False, na=False).to_numpy()
        total_scores = np.where(mask, total_scores, -999.0)

    recs = _select_diverse_top(df, total_scores, top_n=top_n, exclude_indices=seed_indices)
    raw_cos = cosine_sims[recs["_row_idx"].to_numpy(dtype=int)]
    recs["similarity_pct"] = np.clip(((raw_cos + 1.0) / 2.0) * 100.0, 50.0, 99.5).round(1)
    return recs.drop(columns=["_row_idx"])


def recommend_by_profile(
    dataset: MusicDataset,
    target_profile: dict[str, float],
    genre_weights: dict[str, float],
    top_n: int = 10,
    min_popularity: int = 20,
    exclude_track_ids: Iterable[str] = (),
) -> pd.DataFrame:
    """Recommend tracks matching a target audio profile (emotion or situation) and genres."""
    df = dataset.df
    target_raw = np.array([target_profile[col] for col in EMOTION_FEATURES], dtype=np.float32)
    target_norm = (target_raw - dataset.emotion_means) / dataset.emotion_stds

    # Emphasize valence, energy, acousticness, instrumentalness for mood/situation fit
    feature_weights = np.array([1.45, 1.35, 1.0, 1.15, 1.0, 0.75], dtype=np.float32)
    diff = (dataset.emotion_matrix_norm - target_norm) * feature_weights
    distances = np.sqrt(np.mean(diff**2, axis=1))
    audio_fit = np.exp(-0.55 * distances)

    genre_bonus = np.zeros(len(df), dtype=np.float32)
    for idx, gs in enumerate(df["all_genres"]):
        best_w = 0.0
        for g in str(gs).split(","):
            w = genre_weights.get(g.strip(), 0.0)
            if w > best_w:
                best_w = w
        genre_bonus[idx] = best_w * 0.22

    pop_arr = df["popularity"].to_numpy(dtype=np.float32)
    pop_bonus = (pop_arr / 100.0) * 0.07

    total_scores = audio_fit + genre_bonus + pop_bonus
    if min_popularity > 0:
        total_scores = np.where(pop_arr >= min_popularity, total_scores, total_scores - 0.35)

    excluded_ids = {str(track_id) for track_id in exclude_track_ids}
    if excluded_ids:
        total_scores = np.where(df["track_id"].astype(str).isin(excluded_ids), -np.inf, total_scores)

    recs = _select_diverse_top(df, total_scores, top_n=top_n, vary_results=True)
    recs["similarity_pct"] = np.clip(recs["match_score"] * 85.0, 55.0, 99.5).round(1)
    return recs.drop(columns=["_row_idx"])


def recommend_by_emotion_profile(
    dataset: MusicDataset,
    target_profile: dict[str, float],
    genre_weights: dict[str, float],
    top_n: int = 10,
    min_popularity: int = 20,
    exclude_track_ids: Iterable[str] = (),
) -> pd.DataFrame:
    """Recommend tracks matching a target emotional audio profile and preferred genres."""
    return recommend_by_profile(
        dataset=dataset,
        target_profile=target_profile,
        genre_weights=genre_weights,
        top_n=top_n,
        min_popularity=min_popularity,
        exclude_track_ids=exclude_track_ids,
    )
