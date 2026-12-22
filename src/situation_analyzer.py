from __future__ import annotations

from dataclasses import dataclass

from mediapipe.tasks.python import text as mp_text
import numpy as np
import streamlit as st

from src.emotion_analyzer import load_mediapipe_nlp, prepare_nlp_text


@dataclass(frozen=True)
class SituationSpec:
    key: str
    label_ko: str
    emoji: str
    description_ko: str
    anchor_text: str
    audio_profile: dict[str, float]
    genres: dict[str, float]


SITUATION_SPECS: dict[str, SituationSpec] = {
    "study_work": SituationSpec(
        key="study_work",
        label_ko="공부 · 독서 · 업무 집중",
        emoji="📚",
        description_ko="가사 방해가 적고 집중력과 몰입도를 유지해 주는 차분한 트랙입니다.",
        anchor_text="study exam library reading coding programming desk work concentrate focus",
        audio_profile={
            "valence": 0.42,
            "energy": 0.30,
            "danceability": 0.46,
            "acousticness": 0.62,
            "instrumentalness": 0.78,
            "tempo": 95.0,
        },
        genres={
            "study": 1.0,
            "classical": 0.9,
            "piano": 0.9,
            "ambient": 0.85,
            "chill": 0.8,
            "jazz": 0.75,
            "idm": 0.65,
        },
    ),
    "workout": SituationSpec(
        key="workout",
        label_ko="운동 · 러닝 · 트레이닝",
        emoji="🏃",
        description_ko="심박수와 페이스를 끌어올려 주는 강렬하고 에너지 넘치는 리듬입니다.",
        anchor_text="workout gym running jogging fitness exercise cardio weightlifting training",
        audio_profile={
            "valence": 0.68,
            "energy": 0.90,
            "danceability": 0.76,
            "acousticness": 0.04,
            "instrumentalness": 0.05,
            "tempo": 134.0,
        },
        genres={
            "edm": 0.95,
            "dance": 0.95,
            "electronic": 0.9,
            "hip-hop": 0.85,
            "rock": 0.8,
            "hard-rock": 0.8,
            "pop": 0.75,
            "drum-and-bass": 0.85,
        },
    ),
    "drive_travel": SituationSpec(
        key="drive_travel",
        label_ko="드라이브 · 여행 · 야외 산책",
        emoji="🚗",
        description_ko="탁 트인 도로와 풍경에 잘 어울리는 시원하고 경쾌한 사운드입니다.",
        anchor_text="driving road trip highway car travel vacation outdoor walking sunny",
        audio_profile={
            "valence": 0.74,
            "energy": 0.72,
            "danceability": 0.68,
            "acousticness": 0.18,
            "instrumentalness": 0.03,
            "tempo": 116.0,
        },
        genres={
            "pop": 0.95,
            "indie-pop": 0.9,
            "synth-pop": 0.85,
            "k-pop": 0.85,
            "disco": 0.8,
            "funk": 0.8,
            "rock": 0.75,
        },
    ),
    "sleep_rest": SituationSpec(
        key="sleep_rest",
        label_ko="수면 · 취침 전 · 깊은 휴식",
        emoji="🌙",
        description_ko="하루의 피로를 내려놓고 편안히 잠들 수 있도록 돕는 고요한 선율입니다.",
        anchor_text="sleep bedtime night rest nap lying down insomnia quiet dark cozy",
        audio_profile={
            "valence": 0.34,
            "energy": 0.16,
            "danceability": 0.34,
            "acousticness": 0.86,
            "instrumentalness": 0.62,
            "tempo": 78.0,
        },
        genres={
            "sleep": 1.0,
            "ambient": 0.95,
            "new-age": 0.85,
            "piano": 0.85,
            "chill": 0.8,
            "acoustic": 0.75,
            "classical": 0.75,
        },
    ),
    "cafe_chill": SituationSpec(
        key="cafe_chill",
        label_ko="카페 · 브런치 · 아늑한 실내",
        emoji="☕",
        description_ko="커피 한 잔과 함께 여유롭게 듣기 좋은 따뜻하고 세련된 무드입니다.",
        anchor_text="cafe coffee shop brunch cozy restaurant afternoon date chat lounge",
        audio_profile={
            "valence": 0.58,
            "energy": 0.40,
            "danceability": 0.56,
            "acousticness": 0.64,
            "instrumentalness": 0.12,
            "tempo": 100.0,
        },
        genres={
            "acoustic": 0.95,
            "jazz": 0.9,
            "r-n-b": 0.85,
            "soul": 0.85,
            "indie": 0.8,
            "indie-pop": 0.8,
            "singer-songwriter": 0.8,
            "chill": 0.75,
        },
    ),
    "party_gathering": SituationSpec(
        key="party_gathering",
        label_ko="파티 · 모임 · 페스티벌",
        emoji="🎉",
        description_ko="친구들과의 모임이나 축제 분위기를 한껏 띄워 줄 댄스 & 업비트 트랙입니다.",
        anchor_text="party club festival celebration friends gathering dancing drinks weekend",
        audio_profile={
            "valence": 0.82,
            "energy": 0.86,
            "danceability": 0.84,
            "acousticness": 0.06,
            "instrumentalness": 0.02,
            "tempo": 124.0,
        },
        genres={
            "party": 1.0,
            "dance": 0.95,
            "club": 0.9,
            "disco": 0.9,
            "house": 0.85,
            "edm": 0.85,
            "k-pop": 0.8,
            "pop": 0.8,
        },
    ),
    "commute": SituationSpec(
        key="commute",
        label_ko="출퇴근 · 등하교 · 대중교통",
        emoji="🚇",
        description_ko="이동 시간을 지루하지 않게 채워 줄 리드미컬하고 듣기 편한 곡들입니다.",
        anchor_text="commute subway bus train morning going to work school transit",
        audio_profile={
            "valence": 0.62,
            "energy": 0.64,
            "danceability": 0.68,
            "acousticness": 0.22,
            "instrumentalness": 0.02,
            "tempo": 114.0,
        },
        genres={
            "pop": 0.95,
            "k-pop": 0.9,
            "indie-pop": 0.85,
            "r-n-b": 0.8,
            "synth-pop": 0.8,
            "j-pop": 0.75,
            "hip-hop": 0.75,
        },
    ),
    "rainy_reflective": SituationSpec(
        key="rainy_reflective",
        label_ko="비 오는 날 · 새벽 · 창밖 감상",
        emoji="☔",
        description_ko="빗소리나 고요한 새벽 공기와 자연스럽게 어우러지는 어쿠스틱 감성입니다.",
        anchor_text="rain rainy weather umbrella window dawn late night shower mist",
        audio_profile={
            "valence": 0.30,
            "energy": 0.34,
            "danceability": 0.46,
            "acousticness": 0.72,
            "instrumentalness": 0.14,
            "tempo": 90.0,
        },
        genres={
            "acoustic": 0.95,
            "sad": 0.85,
            "indie": 0.85,
            "piano": 0.85,
            "singer-songwriter": 0.85,
            "jazz": 0.8,
            "blues": 0.7,
            "soul": 0.75,
        },
    ),
}


# Curated local-only Korean situation/context cues mapped to English semantics
_KO_SITUATION_MAP: list[tuple[str, str]] = [
    # Study / Work
    ("공부", "study exam concentrate focus"),
    ("시험", "exam study library focus"),
    ("도서관", "library study quiet focus"),
    ("독서", "reading book quiet focus"),
    ("책 읽", "reading book quiet focus"),
    ("코딩", "coding programming desk work focus"),
    ("개발", "programming coding desk work focus"),
    ("과제", "homework assignment study focus"),
    ("야근", "desk work late office concentrate"),
    ("업무", "office desk work concentrate"),
    ("집중", "concentrate focus deep work"),
    ("스터디", "study cafe focus"),
    # Workout
    ("헬스", "gym weightlifting workout exercise"),
    ("운동", "workout exercise fitness training"),
    ("러닝", "running jogging cardio workout"),
    ("달리기", "running jogging cardio"),
    ("조깅", "jogging running cardio"),
    ("등산", "hiking workout outdoor training"),
    ("웨이트", "weightlifting gym workout"),
    ("자전거", "cycling workout exercise"),
    ("다이어트", "cardio workout exercise"),
    ("스트레칭", "stretching yoga workout"),
    # Drive / Travel
    ("드라이브", "driving highway car road trip"),
    ("운전", "driving car road"),
    ("고속도로", "highway driving road trip"),
    ("여행", "travel vacation road trip sunny"),
    ("휴가", "vacation travel sunny"),
    ("바다", "ocean beach travel sunny"),
    ("산책", "outdoor walking park sunny"),
    ("캠핑", "camping outdoor travel"),
    ("피크닉", "picnic outdoor sunny"),
    # Sleep / Rest
    ("잠이 안", "insomnia sleep bedtime night rest"),
    ("잠들", "sleep bedtime night rest"),
    ("자려고", "sleep bedtime night rest"),
    ("취침", "bedtime sleep night"),
    ("낮잠", "nap sleep rest"),
    ("수면", "sleep bedtime rest"),
    ("침대", "bed sleep night rest"),
    ("휴식", "rest cozy lying down"),
    ("명상", "meditation rest quiet sleep"),
    ("반신욕", "bath rest cozy night"),
    # Cafe / Hangout
    ("카페", "cafe coffee shop cozy lounge"),
    ("커피", "coffee cafe shop cozy"),
    ("브런치", "brunch cafe afternoon"),
    ("디저트", "cafe dessert cozy"),
    ("데이트", "date restaurant cafe lounge"),
    ("식사", "restaurant dinner lounge"),
    ("요리", "cooking kitchen cozy afternoon"),
    ("청소", "cleaning home afternoon"),
    # Party / Gathering
    ("파티", "party club celebration dancing"),
    ("클럽", "club party dancing drinks"),
    ("페스티벌", "festival party celebration"),
    ("술자리", "drinks party friends gathering"),
    ("회식", "gathering celebration drinks party"),
    ("친구", "friends gathering party"),
    ("모임", "gathering party friends"),
    ("생일", "birthday party celebration"),
    ("불금", "friday night party club"),
    # Commute
    ("출근", "commute morning subway bus going to work"),
    ("퇴근", "commute evening subway bus transit"),
    ("등교", "commute morning school bus"),
    ("하교", "commute afternoon school transit"),
    ("지하철", "subway commute transit"),
    ("버스", "bus commute transit"),
    ("기차", "train transit commute"),
    ("비행기", "flight travel transit"),
    ("이동", "commute transit"),
    # Rainy / Dawn
    ("비 오", "rainy weather umbrella window"),
    ("비가", "rainy weather window"),
    ("장마", "rainy weather mist"),
    ("우산", "umbrella rainy weather"),
    ("새벽", "dawn late night quiet window"),
    ("밤", "late night quiet"),
    ("창밖", "window rainy reflective"),
    ("샤워", "shower bathroom"),
]


@dataclass
class SituationAnalysisResult:
    raw_text: str
    normalized_text: str
    primary_situation: SituationSpec
    situation_scores: dict[str, float]
    target_profile: dict[str, float]
    target_genres: dict[str, float]


@st.cache_resource(show_spinner=False)
def _get_situation_anchors() -> dict[str, object]:
    nlp = load_mediapipe_nlp()
    return {
        key: nlp.embedder.embed(spec.anchor_text).embeddings[0]
        for key, spec in SITUATION_SPECS.items()
    }


def analyze_situation(user_text: str) -> SituationAnalysisResult:
    """Analyze the user's current activity/situation using MediaPipe TextEmbedder."""
    nlp = load_mediapipe_nlp()
    anchors = _get_situation_anchors()
    normalized = prepare_nlp_text(
        user_text,
        _KO_SITUATION_MAP,
        fallback="everyday cozy indoor afternoon",
        prefix="Right now I am ",
    )

    query_emb = nlp.embedder.embed(normalized).embeddings[0]
    keys = list(SITUATION_SPECS.keys())
    sims = np.array(
        [
            float(mp_text.TextEmbedder.cosine_similarity(query_emb, anchors[k]))
            for k in keys
        ],
        dtype=np.float64,
    )

    centered = sims - sims.mean()
    temperature = 0.024
    exp_scores = np.exp(centered / temperature)
    probs = exp_scores / exp_scores.sum()

    situation_scores = {k: float(p) for k, p in zip(keys, probs)}
    primary_key = max(situation_scores, key=situation_scores.get)  # type: ignore[arg-type]
    primary_spec = SITUATION_SPECS[primary_key]

    feature_names = list(primary_spec.audio_profile.keys())
    target_profile = {
        fname: sum(situation_scores[k] * SITUATION_SPECS[k].audio_profile[fname] for k in keys)
        for fname in feature_names
    }

    target_genres: dict[str, float] = {}
    for k in keys:
        w = situation_scores[k]
        for g, gw in SITUATION_SPECS[k].genres.items():
            target_genres[g] = max(target_genres.get(g, 0.0), w * gw)

    return SituationAnalysisResult(
        raw_text=user_text,
        normalized_text=normalized,
        primary_situation=primary_spec,
        situation_scores=situation_scores,
        target_profile=target_profile,
        target_genres=target_genres,
    )
