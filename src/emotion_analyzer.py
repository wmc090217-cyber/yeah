from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import text as mp_text
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSIFIER_MODEL_PATH = PROJECT_ROOT / "models" / "bert_classifier.tflite"
EMBEDDER_MODEL_PATH = PROJECT_ROOT / "models" / "universal_sentence_encoder.tflite"


@dataclass(frozen=True)
class EmotionSpec:
    key: str
    label_ko: str
    emoji: str
    description_ko: str
    anchor_texts: tuple[str, ...]
    polarity: str  # "positive", "negative", "neutral"
    audio_profile: dict[str, float]
    genres: dict[str, float]


EMOTION_SPECS: dict[str, EmotionSpec] = {
    "joy": EmotionSpec(
        key="joy",
        label_ko="기쁨 · 신남",
        emoji="😄",
        description_ko="밝고 경쾌한 에너지로 기분을 더욱 끌어올려 줄 음악을 찾았습니다.",
        anchor_texts=(
            "I feel super happy, joyful, excited, upbeat, and full of energy!",
            "Great news! I succeeded, feel proud, cheerful, and want to celebrate!",
            "Feeling refreshed, playful, amused, and in a wonderful mood today.",
        ),
        polarity="positive",
        audio_profile={
            "valence": 0.82,
            "energy": 0.78,
            "danceability": 0.76,
            "acousticness": 0.14,
            "instrumentalness": 0.02,
            "tempo": 122.0,
        },
        genres={
            "happy": 1.0,
            "pop": 0.9,
            "dance": 0.9,
            "k-pop": 0.9,
            "disco": 0.8,
            "funk": 0.8,
            "party": 0.85,
            "indie-pop": 0.75,
            "synth-pop": 0.7,
        },
    ),
    "sadness": EmotionSpec(
        key="sadness",
        label_ko="슬픔 · 위로",
        emoji="🌧️",
        description_ko="지치고 먹먹한 마음에 조용히 공감과 위로를 건네는 선율입니다.",
        anchor_texts=(
            "I feel sad, heartbroken, lonely, and want to cry.",
            "I am in a bad mood, upset, hurt, disappointed, and feeling down.",
            "I feel empty, burned out, exhausted, depressed, and have no energy left.",
        ),
        polarity="negative",
        audio_profile={
            "valence": 0.22,
            "energy": 0.34,
            "danceability": 0.44,
            "acousticness": 0.68,
            "instrumentalness": 0.08,
            "tempo": 92.0,
        },
        genres={
            "sad": 1.0,
            "acoustic": 0.9,
            "piano": 0.85,
            "singer-songwriter": 0.85,
            "indie": 0.75,
            "r-n-b": 0.7,
            "soul": 0.75,
            "blues": 0.7,
            "emo": 0.65,
        },
    ),
    "anxiety": EmotionSpec(
        key="anxiety",
        label_ko="불안 · 긴장 완화",
        emoji="🌊",
        description_ko="불안하고 초조한 마음을 차분히 가라앉혀 주는 안정감 있는 음악입니다.",
        anchor_texts=(
            "I feel anxious, nervous, worried, tense, and restless about what happens next.",
            "My heart is racing with nervousness, stage fright, pressure, and uncertainty.",
            "I feel overwhelmed, uneasy, afraid, and need soothing reassurance.",
        ),
        polarity="negative",
        audio_profile={
            "valence": 0.42,
            "energy": 0.30,
            "danceability": 0.45,
            "acousticness": 0.74,
            "instrumentalness": 0.28,
            "tempo": 88.0,
        },
        genres={
            "acoustic": 0.95,
            "chill": 0.9,
            "piano": 0.9,
            "ambient": 0.85,
            "indie": 0.8,
            "singer-songwriter": 0.8,
            "folk": 0.7,
        },
    ),
    "anger": EmotionSpec(
        key="anger",
        label_ko="분노 · 스트레스 해소",
        emoji="🔥",
        description_ko="답답함과 스트레스를 시원하게 날려버릴 강렬한 사운드입니다.",
        anchor_texts=(
            "I am so angry, furious, mad, and irritated right now!",
            "So frustrated, stressed out, annoyed, and fed up with everything.",
            "I want loud intense music to blow off steam and release rage.",
        ),
        polarity="negative",
        audio_profile={
            "valence": 0.34,
            "energy": 0.89,
            "danceability": 0.54,
            "acousticness": 0.05,
            "instrumentalness": 0.05,
            "tempo": 134.0,
        },
        genres={
            "rock": 0.95,
            "alt-rock": 0.9,
            "hard-rock": 0.9,
            "punk-rock": 0.85,
            "metal": 0.8,
            "edm": 0.8,
            "hip-hop": 0.75,
            "electronic": 0.7,
        },
    ),
    "calm": EmotionSpec(
        key="calm",
        label_ko="평온 · 휴식",
        emoji="🌿",
        description_ko="복잡한 생각을 내려놓고 편안하게 숨을 고를 수 있는 잔잔한 음악입니다.",
        anchor_texts=(
            "I feel calm, peaceful, relaxed, serene, and comfortable.",
            "I am sleepy, drowsy, cozy, and want quiet soothing music to rest.",
            "Everything feels tranquil, easygoing, gentle, and unhurried.",
        ),
        polarity="neutral",
        audio_profile={
            "valence": 0.50,
            "energy": 0.24,
            "danceability": 0.46,
            "acousticness": 0.78,
            "instrumentalness": 0.35,
            "tempo": 86.0,
        },
        genres={
            "chill": 1.0,
            "ambient": 0.9,
            "acoustic": 0.85,
            "sleep": 0.85,
            "piano": 0.8,
            "jazz": 0.75,
            "classical": 0.7,
            "new-age": 0.75,
        },
    ),
    "love": EmotionSpec(
        key="love",
        label_ko="설렘 · 감동",
        emoji="💖",
        description_ko="따뜻한 설렘과 벅찬 감동을 담아낸 로맨틱하고 다정한 트랙입니다.",
        anchor_texts=(
            "I feel deeply in love, romantic, affectionate, and fluttering with excitement.",
            "I am so touched, moved, grateful, and warmhearted right now.",
            "Thinking sweetly of someone special with warm tender affection.",
        ),
        polarity="positive",
        audio_profile={
            "valence": 0.66,
            "energy": 0.52,
            "danceability": 0.64,
            "acousticness": 0.42,
            "instrumentalness": 0.02,
            "tempo": 106.0,
        },
        genres={
            "romance": 1.0,
            "r-n-b": 0.9,
            "soul": 0.85,
            "pop": 0.8,
            "k-pop": 0.8,
            "indie-pop": 0.8,
            "acoustic": 0.75,
            "jazz": 0.65,
        },
    ),
    "focus": EmotionSpec(
        key="focus",
        label_ko="집중 · 몰입",
        emoji="🎧",
        description_ko="공부와 작업에 방해되지 않으면서 집중력을 지켜주는 몰입형 사운드입니다.",
        anchor_texts=(
            "I need to study, concentrate, and stay focused on my work or exam.",
            "Reading, coding, and thinking deeply in a quiet environment.",
            "Looking for steady instrumental background music for productivity.",
        ),
        polarity="neutral",
        audio_profile={
            "valence": 0.42,
            "energy": 0.32,
            "danceability": 0.48,
            "acousticness": 0.58,
            "instrumentalness": 0.76,
            "tempo": 96.0,
        },
        genres={
            "study": 1.0,
            "ambient": 0.9,
            "classical": 0.85,
            "piano": 0.85,
            "chill": 0.8,
            "jazz": 0.75,
            "idm": 0.7,
            "acoustic": 0.65,
        },
    ),
}


# Comprehensive local Korean emotion/sentiment expression mappings (ordered longest/negated first)
_KO_PHRASE_MAP: list[tuple[str, str]] = [
    # --- Negated / Idiomatic Negative Expressions (Must match before positive roots) ---
    ("기분이 안 좋", "in a bad mood, upset, unhappy, feeling down"),
    ("기분 안 좋", "in a bad mood, upset, unhappy, feeling down"),
    ("기분이 별로", "in a bad mood, disappointed, unhappy, feeling down"),
    ("기분 별로", "in a bad mood, disappointed, unhappy, feeling down"),
    ("기분이 최악", "in a terrible awful mood, upset, frustrated, sad"),
    ("기분 최악", "in a terrible awful mood, upset, frustrated, sad"),
    ("기분이 나쁘", "in a bad mood, irritated, upset"),
    ("기분이 나빠", "in a bad mood, irritated, upset"),
    ("기분이 축 처", "feeling down, low energy, sad, discouraged"),
    ("축 처지", "feeling down, low energy, sad, discouraged"),
    ("기운이 없", "no energy, exhausted, feeling down, depressed"),
    ("기운 없", "no energy, exhausted, feeling down, depressed"),
    ("힘이 빠", "drained, exhausted, discouraged, sad"),
    ("힘빠", "drained, exhausted, discouraged, sad"),
    ("힘이 없", "weak, exhausted, discouraged, sad"),
    ("의욕이 없", "unmotivated, empty, burned out, depressed"),
    ("의욕 없", "unmotivated, empty, burned out, depressed"),
    ("아무것도 하기 싫", "burned out, depressed, unmotivated, exhausted"),
    ("하기 싫", "reluctant, frustrated, unmotivated, tired"),
    ("행복하지 않", "not happy, feeling sad and down"),
    ("기쁘지 않", "not happy, feeling low and sad"),
    ("즐겁지 않", "not enjoying, feeling bored and down"),
    ("신나지 않", "not excited, low energy, tired"),
    ("안 기뻐", "not happy, sad"),
    ("안 행복", "not happy, feeling sad"),
    ("안 즐거", "not happy, bored, down"),
    ("재미없", "bored, unmotivated, dull, feeling flat"),
    ("잠이 안 와", "cannot sleep, restless, anxious, sleepless late night"),
    ("잠 안 와", "cannot sleep, restless, anxious, sleepless late night"),
    ("집중이 안", "cannot concentrate, distracted, stressed"),
    ("마음이 안 놓", "worried, uneasy, anxious"),
    ("시험 망", "failed exam, devastated, stressed, upset, sad"),
    ("망했", "ruined, devastated, upset, stressed"),
    ("망쳐", "ruined, devastated, upset, stressed"),
    ("멘탈 나", "mentally overwhelmed, stressed, devastated"),
    ("멘붕", "panicked, overwhelmed, stressed, anxious"),
    ("현타", "empty, disillusioned, discouraged, sad"),
    ("번아웃", "burned out, exhausted, empty, depressed"),
    ("눈물이 날 것 같", "moved to tears, deeply emotional"),
    ("감동받아", "deeply touched, moved, warmhearted, grateful"),
    ("감동받았", "deeply touched, moved, warmhearted, grateful"),
    ("감동이", "deeply touched, moved, warmhearted"),
    ("감동적", "touching, moving, warmhearted"),
    ("울컥", "deeply moved, emotional, teary"),
    # --- Joy / Pride / Excitement ---
    ("행복", "very happy, joyful, cheerful"),
    ("기쁘", "happy, joyful, cheerful"),
    ("기뻐", "happy, joyful, cheerful"),
    ("기쁨", "joyful, happy"),
    ("기분이 좋", "in a great happy cheerful mood"),
    ("기분 좋", "in a great happy cheerful mood"),
    ("기분 최고", "feeling amazing, ecstatic, joyful, celebratory"),
    ("기분 째", "ecstatic, overjoyed, super excited"),
    ("날아갈 것 같", "ecstatic, overjoyed, super happy"),
    ("신나", "excited, upbeat, energetic, fun"),
    ("신난", "excited, upbeat, energetic, fun"),
    ("신남", "excited, upbeat, energetic, fun"),
    ("들뜨", "excited, cheerful, energetic"),
    ("들뜬", "excited, cheerful, energetic"),
    ("즐거", "joyful, fun, cheerful"),
    ("재밌", "fun, amused, cheerful, upbeat"),
    ("재미있", "fun, amused, cheerful, upbeat"),
    ("웃기", "funny, amused, cheerful"),
    ("웃겨", "funny, amused, cheerful"),
    ("상쾌", "refreshed, upbeat, bright, happy"),
    ("개운", "refreshed, energized, cheerful"),
    ("뿌듯", "proud, accomplished, happy, satisfied"),
    ("자랑스럽", "proud, joyful, celebratory"),
    ("성공", "succeeded, proud, celebratory, happy"),
    ("합격", "passed exam, celebratory, ecstatic, joyful"),
    ("최고", "amazing, awesome, joyful"),
    ("다행", "relieved, glad, warmhearted"),
    ("감사", "grateful, warmhearted, happy"),
    ("고마", "grateful, warmhearted, affectionate"),
    ("파티", "party, celebration, dance, upbeat"),
    ("여행", "travel, upbeat, excited, cheerful"),
    ("드라이브", "driving, upbeat, energetic, fun"),
    ("운동", "workout, energetic, pumped, upbeat"),
    ("기대돼", "excited, looking forward, upbeat"),
    ("기대되", "excited, looking forward, upbeat"),
    ("벅차", "overwhelmed with joy, touched, excited"),
    # --- Sadness / Hurt / Emptiness ---
    ("슬프", "sad, sorrowful, crying"),
    ("슬퍼", "sad, sorrowful, crying"),
    ("슬픔", "sadness, grief, sorrow"),
    ("우울", "depressed, sad, gloomy, feeling down"),
    ("울적", "melancholy, gloomy, sad, down"),
    ("속상", "upset, hurt, sad, disappointed"),
    ("서운", "hurt, disappointed, lonely, sad"),
    ("섭섭", "disappointed, lonely, sad"),
    ("아쉬", "disappointed, regretful, wistful"),
    ("후회", "regretful, sad, heavy-hearted"),
    ("눈물", "crying, tearful, heartbroken, sad"),
    ("울고", "crying, heartbroken, sad"),
    ("울었", "cried, heartbroken, sad"),
    ("외롭", "lonely, isolated, sad"),
    ("외로", "lonely, isolated, sad"),
    ("쓸쓸", "lonely, melancholy, blue"),
    ("적적", "lonely, quiet, melancholy"),
    ("허전", "empty, lonely, sad"),
    ("허무", "empty, hollow, disillusioned, sad"),
    ("공허", "empty, hollow, depressed, lonely"),
    ("무기력", "burned out, depressed, exhausted, empty"),
    ("그립", "missing someone, nostalgic, sad"),
    ("그리워", "missing someone, nostalgic, sad"),
    ("이별", "heartbroken, breakup, sad"),
    ("헤어졌", "breakup, heartbroken, sad"),
    ("헤어지", "breakup, heartbroken, sad"),
    ("실연", "heartbroken, sad"),
    ("상처", "emotionally hurt, heartbroken, sad"),
    ("미어", "heart aching, heartbroken, sad"),
    ("서럽", "sorrowful, crying, hurt, sad"),
    ("비참", "miserable, depressed, sad"),
    ("처량", "pitiful, lonely, sad"),
    ("위로", "needing comfort, sad, gentle"),
    ("지쳤", "exhausted, weary, burned out, sad"),
    ("지쳐", "exhausted, weary, burned out, sad"),
    ("지친", "exhausted, weary, burned out"),
    ("힘들", "struggling, exhausted, sad"),
    ("힘드", "struggling, exhausted, sad"),
    ("괴롭", "suffering, pained, distressed, sad"),
    ("아파", "hurting, pained, sad"),
    ("별로야", "in a bad mood, unhappy, disappointed"),
    ("심심", "bored, restless, unstimulated"),
    ("따분", "bored, dull, restless"),
    ("지루", "bored, dull, tired"),
    # --- Anxiety / Nervousness / Worry ---
    ("불안", "anxious, worried, uneasy, nervous"),
    ("초조", "restless, anxious, nervous, tense"),
    ("긴장", "nervous, tense, pressured, anxious"),
    ("떨리", "nervous, trembling, anxious, tense"),
    ("떨려", "nervous, trembling, anxious, tense"),
    ("걱정", "worried, anxious, uneasy"),
    ("두렵", "afraid, fearful, anxious"),
    ("두려", "afraid, fearful, anxious"),
    ("무섭", "scared, fearful, anxious"),
    ("무서", "scared, fearful, anxious"),
    ("막막", "helpless, uncertain, anxious, worried"),
    ("부담", "pressured, stressed, anxious"),
    ("면접", "job interview, nervous, tense, anxious"),
    ("발표", "presentation, nervous, tense, anxious"),
    ("조마조마", "anxious, nervous, uneasy"),
    ("혼란", "confused, overwhelmed, anxious"),
    # --- Anger / Frustration / Stress ---
    ("화나", "angry, furious, mad"),
    ("화가", "angry, furious, mad"),
    ("짜증", "annoyed, irritated, frustrated"),
    ("열받", "furious, angry, mad"),
    ("분노", "rage, angry, furious"),
    ("빡치", "furious, angry, mad"),
    ("빡쳐", "furious, angry, mad"),
    ("스트레스", "stressed out, frustrated, tense"),
    ("답답", "frustrated, suffocated, stressed"),
    ("복잡", "overwhelmed, stressed, tangled"),
    ("억울", "unfair, frustrated, angry, upset"),
    ("싸웠", "had an argument, angry, upset, frustrated"),
    ("싸워", "arguing, angry, upset, frustrated"),
    ("미치겠", "frustrated, stressed, furious"),
    ("폭발", "rage, intense, angry"),
    ("싫어", "dislike, irritated, upset"),
    ("최악", "terrible, awful, angry, upset"),
    ("야근", "overworked, stressed, frustrated"),
    ("어이없", "ridiculous, annoyed, frustrated"),
    ("황당", "frustrated, annoyed, shocked"),
    # --- Calm / Rest / Sleepy ---
    ("평온", "calm, peaceful, serene"),
    ("평화", "peaceful, calm, serene"),
    ("편안", "comfortable, relaxed, peaceful"),
    ("편하", "comfortable, relaxed, calm"),
    ("차분", "calm, quiet, serene"),
    ("잔잔", "gentle, calm, peaceful"),
    ("여유", "relaxed, cozy, peaceful"),
    ("휴식", "rest, relaxed, peaceful"),
    ("쉬고", "resting, relaxed, calm"),
    ("힐링", "healing, peaceful, soothing, calm"),
    ("노곤", "cozy, sleepy, drowsy, peaceful rest"),
    ("피곤", "sleepy, drowsy, cozy rest, taking a break"),
    ("졸려", "sleepy, drowsy, restful, calm"),
    ("졸리", "sleepy, drowsy, restful, calm"),
    ("자고", "sleepy, restful, calm"),
    ("멍", "taking a breather, peaceful quiet, chill"),
    ("아무 생각", "peaceful quiet mind, resting, calm"),
    ("밤", "late night, quiet, calm"),
    ("새벽", "dawn, quiet, calm, nostalgic"),
    ("산책", "walking peacefully, relaxed"),
    ("카페", "cozy cafe, chill, relaxed"),
    ("평범", "ordinary, calm, peaceful"),
    ("무난", "calm, neutral, peaceful"),
    ("비 오는", "rainy, gentle, calm, nostalgic"),
    # --- Love / Romance ---
    ("설레", "romantic excitement, crush, heart fluttering"),
    ("설렘", "romantic excitement, crush"),
    ("사랑", "love, romantic, affectionate"),
    ("좋아하", "affectionate, crush, romantic"),
    ("연애", "dating, love, romantic"),
    ("데이트", "romantic date, sweet, affectionate"),
    ("달달", "sweet, romantic, tender"),
    ("로맨틱", "romantic, tender, warm"),
    ("두근", "heart fluttering, romantic, excited"),
    ("보고 싶", "missing someone, affectionate, romantic"),
    ("고백", "confession, love, romantic"),
    ("애인", "partner, love, romantic"),
    ("남자친구", "boyfriend, love, romantic"),
    ("여자친구", "girlfriend, love, romantic"),
    # --- Focus / Study ---
    ("공부", "study, concentrate, focus, reading"),
    ("집중", "focus, concentrate, deep work"),
    ("과제", "assignment, study, focus, work"),
    ("시험", "exam, study, focus"),
    ("독서", "reading, quiet, focus"),
    ("작업", "working, coding, focus, concentrate"),
    ("코딩", "coding, programming, focus, concentrate"),
    ("몰입", "deep focus, concentrate"),
    ("도서관", "library, quiet, study, focus"),
]


@dataclass
class EmotionAnalysisResult:
    raw_text: str
    normalized_text: str
    sentiment_label: str
    sentiment_confidence: float
    primary_emotion: EmotionSpec
    emotion_scores: dict[str, float]
    target_profile: dict[str, float]
    target_genres: dict[str, float]


class _MediaPipeNLP:
    """Wrapper holding MediaPipe TextClassifier and TextEmbedder + multi-anchor embeddings."""

    def __init__(self, classifier_path: Path, embedder_path: Path):
        if not classifier_path.exists() or not embedder_path.exists():
            raise FileNotFoundError(
                "MediaPipe 모델 파일이 없습니다. models/bert_classifier.tflite 및 "
                "models/universal_sentence_encoder.tflite 파일을 확인해 주세요."
            )

        clf_opts = mp_text.TextClassifierOptions(
            base_options=mp_python.BaseOptions(
                model_asset_buffer=classifier_path.read_bytes()
            )
        )
        emb_opts = mp_text.TextEmbedderOptions(
            base_options=mp_python.BaseOptions(
                model_asset_buffer=embedder_path.read_bytes()
            ),
            l2_normalize=True,
        )
        self.classifier = mp_text.TextClassifier.create_from_options(clf_opts)
        self.embedder = mp_text.TextEmbedder.create_from_options(emb_opts)
        self.anchor_embeddings: dict[str, list[object]] = {
            key: [self.embedder.embed(t).embeddings[0] for t in spec.anchor_texts]
            for key, spec in EMOTION_SPECS.items()
        }


@st.cache_resource(show_spinner=False)
def load_mediapipe_nlp() -> _MediaPipeNLP:
    return _MediaPipeNLP(CLASSIFIER_MODEL_PATH, EMBEDDER_MODEL_PATH)


def prepare_nlp_text(
    user_text: str,
    phrase_map: list[tuple[str, str]],
    fallback: str = "ordinary neutral everyday mood",
    prefix: str = "I feel ",
) -> str:
    """Translate local Korean cues to English text for MediaPipe English models."""
    text_clean = user_text.strip()
    has_hangul = bool(re.search(r"[가-힣]", text_clean))
    if not has_hangul:
        return text_clean

    matched_items: list[tuple[int, str]] = []
    lowered = text_clean
    covered_spans: list[tuple[int, int]] = []
    for ko_cue, en_phrase in phrase_map:
        for m in re.finditer(re.escape(ko_cue), lowered):
            span = m.span()
            overlaps = any(not (span[1] <= s[0] or span[0] >= s[1]) for s in covered_spans)
            if not overlaps:
                covered_spans.append(span)
                matched_items.append((span[0], en_phrase))

    # Preserve original Korean clause order so "tired but proud" keeps nuance
    matched_items.sort(key=lambda x: x[0])
    matched_en = [phrase for _, phrase in matched_items]

    english_tokens = re.findall(r"[A-Za-z][A-Za-z0-9'\-]+", text_clean)
    parts = matched_en + english_tokens
    if parts:
        return prefix + ", ".join(parts)

    return fallback


def _prepare_nlp_text(user_text: str) -> str:
    return prepare_nlp_text(user_text, _KO_PHRASE_MAP, "I feel ordinary and calm today.")


def _detect_polarity_override(normalized_text: str) -> tuple[float, float] | None:
    """Detect explicit negative/positive cues when BERT SST-2 movie model misreads nuance."""
    low = normalized_text.lower()
    neg_cues = (
        "bad mood", "not happy", "unhappy", "sad", "depressed", "lonely",
        "melancholy", "sorrow", "crying", "heartbroken", "upset", "hurt",
        "disappointed", "burned out", "empty", "anxious", "nervous", "worried",
        "angry", "furious", "frustrated", "irritated", "stressed", "cannot sleep",
        "afraid", "scared", "bored",
    )
    pos_cues = (
        "happy", "joyful", "excited", "cheerful", "ecstatic", "proud",
        "celebratory", "love", "romantic", "touched", "grateful",
    )
    calm_cues = ("cozy", "sleepy", "drowsy", "peaceful", "tranquil", "calm", "taking a breather")
    neg_hits = sum(1 for c in neg_cues if c in low)
    pos_hits = sum(1 for c in pos_cues if c in low)
    calm_hits = sum(1 for c in calm_cues if c in low)
    if calm_hits > 0 and neg_hits == 0 and pos_hits == 0:
        return (0.60, 0.40)
    if neg_hits > 0 and pos_hits == 0:
        return (0.08, 0.92)
    if pos_hits > 0 and neg_hits == 0:
        return (0.92, 0.08)
    return None


def analyze_emotion(user_text: str, mode: str = "match") -> EmotionAnalysisResult:
    """Analyze the user's emotion using MediaPipe TextClassifier and multi-anchor TextEmbedder."""
    nlp = load_mediapipe_nlp()
    normalized = _prepare_nlp_text(user_text)

    # 1. MediaPipe TextClassifier (MobileBERT SST-2 sentiment polarity)
    clf_result = nlp.classifier.classify(normalized)
    cat_scores = {
        c.category_name.lower(): float(c.score)
        for c in clf_result.classifications[0].categories
    }
    pos_score = cat_scores.get("positive", 0.5)
    neg_score = cat_scores.get("negative", 0.5)

    # Calibrate extreme SST-2 misclassifications when clear emotional polarity cues exist
    override = _detect_polarity_override(normalized)
    if override is not None:
        pos_score = 0.45 * pos_score + 0.55 * override[0]
        neg_score = 0.45 * neg_score + 0.55 * override[1]

    sentiment_label = "positive" if pos_score >= neg_score else "negative"
    sentiment_confidence = max(pos_score, neg_score)

    # 2. MediaPipe TextEmbedder (multi-prototype max+mean cosine similarity)
    query_emb = nlp.embedder.embed(normalized).embeddings[0]
    raw_sims: dict[str, float] = {}
    for key, anchor_list in nlp.anchor_embeddings.items():
        sims_for_key = [
            float(mp_text.TextEmbedder.cosine_similarity(query_emb, a_emb))
            for a_emb in anchor_list
        ]
        sims_sorted = sorted(sims_for_key, reverse=True)
        # Blend top match (70%) and second match (30%) for robust prototype matching
        raw_sims[key] = 0.70 * sims_sorted[0] + 0.30 * sims_sorted[min(1, len(sims_sorted) - 1)]

    # 3. Polarity-consistent fusion so negative states never collapse into "calm" or "joy"
    keys = list(EMOTION_SPECS.keys())
    sim_arr = np.array([raw_sims[k] for k in keys], dtype=np.float64)

    polarity_shift = np.zeros(len(keys), dtype=np.float64)
    for i, k in enumerate(keys):
        pol = EMOTION_SPECS[k].polarity
        if pol == "positive":
            polarity_shift[i] = 0.085 * (pos_score - 0.5)
        elif pol == "negative":
            polarity_shift[i] = 0.095 * (neg_score - 0.5)
        elif k == "calm" and neg_score > 0.65:
            # Penalize "calm" when the user clearly expressed negative distress
            polarity_shift[i] = -0.045 * (neg_score - 0.5)

    adjusted = sim_arr + polarity_shift
    centered = adjusted - adjusted.mean()
    temperature = 0.022
    exp_scores = np.exp(centered / temperature)
    probs = exp_scores / exp_scores.sum()

    emotion_scores = {k: float(p) for k, p in zip(keys, probs)}
    primary_key = max(emotion_scores, key=emotion_scores.get)  # type: ignore[arg-type]
    primary_spec = EMOTION_SPECS[primary_key]

    feature_names = list(primary_spec.audio_profile.keys())
    target_profile = {
        fname: sum(emotion_scores[k] * EMOTION_SPECS[k].audio_profile[fname] for k in keys)
        for fname in feature_names
    }

    target_genres: dict[str, float] = {}
    for k in keys:
        w = emotion_scores[k]
        for g, gw in EMOTION_SPECS[k].genres.items():
            target_genres[g] = max(target_genres.get(g, 0.0), w * gw)

    if mode == "uplift" and primary_key in ("sadness", "anger", "anxiety"):
        target_profile["valence"] = min(0.75, target_profile["valence"] + 0.30)
        target_profile["energy"] = 0.60 if primary_key == "sadness" else 0.45
        target_profile["acousticness"] = 0.36 if primary_key == "sadness" else 0.56
        for g in ("happy", "chill", "pop", "indie-pop", "acoustic"):
            target_genres[g] = max(target_genres.get(g, 0.0), 0.75)

    return EmotionAnalysisResult(
        raw_text=user_text,
        normalized_text=normalized,
        sentiment_label=sentiment_label,
        sentiment_confidence=sentiment_confidence,
        primary_emotion=primary_spec,
        emotion_scores=emotion_scores,
        target_profile=target_profile,
        target_genres=target_genres,
    )
