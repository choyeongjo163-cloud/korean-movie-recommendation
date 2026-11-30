import pickle
from collections import Counter
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="한국 영화 텍스트 기반 추천 시스템 비교",
    page_icon="🎬",
    layout="wide",
)

ARTIFACT_DIR = Path("artifacts")
FIGURE_DIR = Path("figures")
MODEL_NAMES = ["TF-IDF", "Word2Vec", "Sentence-BERT"]


@st.cache_data
def load_artifacts():
    """노트북에서 사전 계산·저장한 전처리 데이터, 유사도 행렬, 평가 요약을 로드합니다."""
    movies_df = pd.read_pickle(ARTIFACT_DIR / "movies_preprocessed.pkl")
    sim_matrices = {
        "TF-IDF": np.load(ARTIFACT_DIR / "sim_tfidf.npy"),
        "Word2Vec": np.load(ARTIFACT_DIR / "sim_word2vec.npy"),
        "Sentence-BERT": np.load(ARTIFACT_DIR / "sim_sbert.npy"),
    }
    with open(ARTIFACT_DIR / "evaluation_summary.pkl", "rb") as f:
        eval_summary = pickle.load(f)
    return movies_df, sim_matrices, eval_summary


def get_top_k(sim_matrix: np.ndarray, movie_idx: int, k: int = 5) -> list[tuple[int, float]]:
    """자기 자신을 제외하고 코사인 유사도 상위 k개 영화 (인덱스, 유사도)를 반환합니다."""
    scores = sim_matrix[movie_idx].copy()
    scores[movie_idx] = -np.inf
    top_indices = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top_indices]


def jaccard_sim(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def compute_query_metrics(movies_df: pd.DataFrame, query_idx: int, recs_by_model: dict) -> pd.DataFrame:
    """선택된 기준 영화 1편에 대한 모델별 Top 5 정량 지표를 계산합니다."""
    q_genres = set(movies_df.loc[query_idx, "genres_list"])
    q_keywords = set(movies_df.loc[query_idx, "keywords_list"])

    rows = []
    for m_name in MODEL_NAMES:
        recs = recs_by_model[m_name]
        sims = [score for _, score in recs]
        g_hits = [int(len(q_genres & set(movies_df.loc[r_idx, "genres_list"])) >= 1) for r_idx, _ in recs]
        g_jaccs = [jaccard_sim(q_genres, set(movies_df.loc[r_idx, "genres_list"])) for r_idx, _ in recs]
        k_jaccs = [jaccard_sim(q_keywords, set(movies_df.loc[r_idx, "keywords_list"])) for r_idx, _ in recs]
        rows.append({
            "모델": m_name,
            "평균 코사인 유사도": round(float(np.mean(sims)), 4),
            "장르 일치율(%)": round(float(np.mean(g_hits)) * 100, 1),
            "장르 Jaccard@5": round(float(np.mean(g_jaccs)), 4),
            "키워드 Jaccard@5": round(float(np.mean(k_jaccs)), 4),
        })
    return pd.DataFrame(rows)


def render_recommendation_tab(movies_df: pd.DataFrame, sim_matrices: dict):
    """탭 1: 영화 검색, 기준 영화 정보, 3개 모델 Top 5 비교 및 시각화."""
    col_search, col_select = st.columns([1, 2])
    with col_search:
        search_query = st.text_input(
            "영화 제목 검색 (부분 일치)",
            value="",
            placeholder="예: 제주, 비밀, 서울, 001...",
        ).strip()

    if search_query:
        mask = movies_df["title"].str.contains(search_query, case=False, na=False, regex=False)
        filtered_indices = movies_df.index[mask].tolist()
    else:
        filtered_indices = movies_df.index.tolist()

    with col_select:
        if not filtered_indices:
            st.warning(f"'{search_query}'에 해당하는 영화가 없습니다. 다른 검색어를 입력해 주세요.")
            return
        selected_idx = st.selectbox(
            f"기준 영화 선택 (검색 결과: {len(filtered_indices)}편)",
            options=filtered_indices,
            format_func=lambda idx: (
                f"{movies_df.loc[idx, 'title']} "
                f"({int(movies_df.loc[idx, 'release_year'])} | {movies_df.loc[idx, 'genres_str']})"
            ),
        )

    q_row = movies_df.loc[selected_idx]

    # 기준 영화 상세 정보 카드
    with st.container(border=True):
        st.subheader(f"🎥 {q_row['title']}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("개봉연도", f"{int(q_row['release_year'])}년")
        m2.metric("평점", f"{q_row['vote_average']:.1f} / 10")
        m3.metric("투표 수", f"{int(q_row['vote_count']):,}명")
        m4.metric("상영시간", f"{int(q_row['runtime'])}분")

        st.markdown(f"**장르:** `{q_row['genres_str']}` &nbsp;|&nbsp; **키워드:** `{q_row['keywords_str']}`")
        st.markdown(f"**줄거리:** {q_row['clean_overview']}")

    # 모델별 Top 5 계산 및 공통 추천 빈도 집계
    recs_by_model = {m: get_top_k(sim_matrices[m], selected_idx, k=5) for m in MODEL_NAMES}
    rec_freq = Counter(r_idx for m in MODEL_NAMES for r_idx, _ in recs_by_model[m])

    st.markdown("### 🔎 세 모델 Top 5 추천 결과 비교")
    st.caption("🌟 3개 모델 공통 추천 / ✨ 2개 모델 공통 추천 영화는 배지로 강조 표시됩니다.")

    cols = st.columns(3)
    for col, m_name in zip(cols, MODEL_NAMES):
        with col:
            st.markdown(f"#### {m_name}")
            for rank, (r_idx, score) in enumerate(recs_by_model[m_name], start=1):
                r_row = movies_df.loc[r_idx]
                freq = rec_freq[r_idx]
                badge = ""
                if freq == 3:
                    badge = " `🌟 3모델 공통`"
                elif freq == 2:
                    badge = " `✨ 2모델 공통`"

                with st.container(border=True):
                    st.markdown(f"**{rank}위. {r_row['title']}**{badge}")
                    st.markdown(
                        f"유사도: **`{score:.4f}`** &nbsp;|&nbsp; "
                        f"{int(r_row['release_year'])}년 &nbsp;|&nbsp; ★ {r_row['vote_average']:.1f}"
                    )
                    st.caption(f"장르: {r_row['genres_str']}")
                    st.caption(f"키워드: {r_row['keywords_str']}")

    # 선택 영화 기준 모델별 유사도 및 일치율 차트
    st.markdown("### 📈 선택 영화 기준 모델별 정량 비교")
    query_metrics_df = compute_query_metrics(movies_df, selected_idx, recs_by_model)

    chart_col1, chart_col2 = st.columns([1.1, 1.2])
    with chart_col1:
        st.dataframe(query_metrics_df, width="stretch", hide_index=True)

        common_3 = [movies_df.loc[i, "title"] for i, c in rec_freq.items() if c == 3]
        common_2 = [movies_df.loc[i, "title"] for i, c in rec_freq.items() if c == 2]
        st.info(
            f"**3개 모델 공통 추천 ({len(common_3)}편):** {', '.join(common_3) if common_3 else '없음'}\n\n"
            f"**2개 모델 공통 추천 ({len(common_2)}편):** {', '.join(common_2) if common_2 else '없음'}"
        )

    with chart_col2:
        sim_rows = [
            {
                "모델": m_name,
                "순위": f"{rank}위",
                "추천영화": movies_df.loc[r_idx, "title"],
                "코사인유사도": round(score, 4),
            }
            for m_name in MODEL_NAMES
            for rank, (r_idx, score) in enumerate(recs_by_model[m_name], start=1)
        ]
        sim_chart_df = pd.DataFrame(sim_rows)
        chart = (
            alt.Chart(sim_chart_df)
            .mark_bar()
            .encode(
                x=alt.X("순위:N", sort=["1위", "2위", "3위", "4위", "5위"]),
                y=alt.Y("코사인유사도:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("모델:N", sort=MODEL_NAMES),
                xOffset="모델:N",
                tooltip=["모델", "순위", "추천영화", "코사인유사도"],
            )
            .properties(height=300, title="Top 5 순위별 코사인 유사도 비교")
        )
        st.altair_chart(chart, width="stretch")


def render_evaluation_tab(eval_summary: dict):
    """탭 2: 전체 500편 기준 모델 정량 평가 및 EDA/비교 시각화."""
    eval_df = eval_summary["eval_df"]
    overlap_count_mat = eval_summary["overlap_count_mat"]
    three_way = eval_summary["three_way_overlap"]

    st.markdown("### 📊 전체 500편 기준 모델 정량 평가 요약")
    c1, c2, c3 = st.columns(3)
    c1.metric("분석 대상 영화", "500편")
    c2.metric("SBERT 사전학습 모델", eval_summary["sbert_model_name"])
    c3.metric("3개 모델 평균 공통 추천", f"{three_way:.2f}편 / 5편")

    st.dataframe(eval_df, width="stretch", hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### 모델 간 평균 Top 5 공통 추천 편수")
        st.dataframe(overlap_count_mat, width="stretch")

    with col_right:
        st.markdown("#### 모델 특성 요약")
        st.markdown(
            "- **TF-IDF (Unigram+Bigram)**: 장르·키워드·핵심 어휘의 정확한 문자열 일치를 반영해 장르 일치율(`Jaccard@5`)이 가장 높습니다.\n"
            "- **Word2Vec (Skip-gram + TF-IDF 가중평균)**: TF-IDF와 높은 추천 일관성을 공유하면서도 동시출현 단어 맥락을 반영합니다.\n"
            "- **Sentence-BERT (`ko-sroberta-multitask`)**: 자연어 문장 의미 유사도를 포착하여 장르가 달라도 서사·분위기가 유사한 작품을 폭넓게 추천합니다."
        )

    fig_q = FIGURE_DIR / "07_model_quantitative_comparison.png"
    fig_o = FIGURE_DIR / "08_model_overlap_heatmap.png"
    if fig_q.exists() and fig_o.exists():
        f1, f2 = st.columns([1.4, 1.0])
        with f1:
            st.image(str(fig_q), caption="모델별 장르·키워드 Jaccard@5 및 유사도 분포")
        with f2:
            st.image(str(fig_o), caption="모델 간 Top 5 평균 공통 추천 편수 히트맵")

    with st.expander("📁 1단계 EDA 시각화 결과 보기"):
        eda_figs = [
            ("01_release_year_distribution.png", "개봉연도별 영화 편수 추이"),
            ("02_genre_distribution.png", "장르별 영화 출현 빈도"),
            ("03_keyword_distribution_wordcloud.png", "키워드 빈도 및 워드클라우드"),
            ("04_numeric_distributions.png", "평점·투표수·인기도·상영시간 분포"),
            ("05_numeric_correlation_heatmap.png", "수치형 변수 상관관계 히트맵"),
            ("06_overview_length_distribution.png", "줄거리 길이 분포"),
        ]
        for idx in range(0, len(eda_figs), 2):
            ec1, ec2 = st.columns(2)
            for col_box, (fname, cap) in zip([ec1, ec2], eda_figs[idx : idx + 2]):
                fpath = FIGURE_DIR / fname
                if fpath.exists():
                    col_box.image(str(fpath), caption=cap)


def main():
    st.title("🎬 한국 영화 텍스트 기반 추천 시스템 비교")
    st.markdown(
        "`가상한국영화정보.xlsx`(500편)의 줄거리·장르·키워드를 기반으로 구축한 "
        "**TF-IDF**, **Word2Vec**, **Sentence-BERT** 세 가지 추천 모델의 결과를 비교합니다."
    )

    movies_df, sim_matrices, eval_summary = load_artifacts()

    tab1, tab2 = st.tabs(["🎬 영화별 추천 비교", "📊 전체 모델 정량 평가"])
    with tab1:
        render_recommendation_tab(movies_df, sim_matrices)
    with tab2:
        render_evaluation_tab(eval_summary)


if __name__ == "__main__":
    main()
