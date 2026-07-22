"""
임상데이터 분석 실습 진단 도구함
강의 워크플로우 순서 그대로 구성:
  0 연구목적 이해 (직접 정의) → 1 Data Validation → 2 Missing Values →
  3 Outliers → 4 교란변수 체크 → 5 클래스 불균형 → 6 데이터타입별 검정 자동선택

사용법: from analysis_toolkit import *
"""
import numpy as np
import pandas as pd
from scipy import stats


# ── 1. DATA VALIDATION: 값 자체가 말이 안 되는 오류 찾기 ──────────────
def validate_ranges(df: pd.DataFrame, rules: dict) -> dict:
    """
    rules 예: {"age": (0, 120), "bmi": (10, 60)}
    범위를 벗어나는 '있을 수 없는 값'을 찾는다 (통계적 이상치와는 다름 — 논리적 오류).
    """
    issues = {}
    for col, (lo, hi) in rules.items():
        if col not in df.columns:
            continue
        bad = df[(df[col] < lo) | (df[col] > hi)]
        if len(bad):
            issues[col] = bad[["patient_id", col]] if "patient_id" in df.columns else bad[[col]]
    return issues


# ── 2. MISSING VALUES: MCAR/MAR 스크리닝 (MNAR은 통계로 증명 불가) ──────
def missingness_summary(df: pd.DataFrame) -> pd.Series:
    """컬럼별 결측률. 5% 이상이면 원인을 반드시 확인."""
    rate = df.isna().mean().sort_values(ascending=False)
    return rate[rate > 0]


def screen_missing_mechanism(df: pd.DataFrame, target_col: str, candidate_predictors: list) -> pd.DataFrame:
    """
    target_col의 결측 여부(0/1 인디케이터)가 다른 관측변수와 통계적으로 관련 있는지 검정.
    - 관련 있음(p<0.05) → MAR(관측변수로 설명되는 결측) 가능성
    - 관련 없음         → MCAR 가능성 (단, MNAR도 배제 못 함 — 도메인 지식 필요)
    """
    is_missing = df[target_col].isna().astype(int)
    if is_missing.sum() == 0:
        return pd.DataFrame()
    rows = []
    for col in candidate_predictors:
        if col == target_col or col not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            g0 = df.loc[is_missing == 0, col].dropna()
            g1 = df.loc[is_missing == 1, col].dropna()
            if len(g0) > 5 and len(g1) > 5:
                t, p = stats.ttest_ind(g0, g1, equal_var=False)
                rows.append({"변수": col, "검정": "t-test", "p_value": round(p, 4)})
        else:
            ct = pd.crosstab(df[col], is_missing)
            if ct.shape[0] > 1 and ct.shape[1] > 1:
                chi2, p, _, _ = stats.chi2_contingency(ct)
                rows.append({"변수": col, "검정": "카이제곱", "p_value": round(p, 4)})
    out = pd.DataFrame(rows).sort_values("p_value") if rows else pd.DataFrame()
    return out


# ── 3. OUTLIERS: 통계적으로 극단적인 값 (오류가 아닐 수도 있음) ─────────
def detect_outliers_iqr(df: pd.DataFrame, col: str) -> pd.DataFrame:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return df[(df[col] < lo) | (df[col] > hi)]


# ── 4. 교란변수 체크: 보정 전후 효과 크기 비교 (1차 스크리닝용) ────────
def confounder_check(df: pd.DataFrame, exposure: str, outcome: str, confounder: str) -> dict:
    """
    exposure -> outcome 관계가 confounder 보정 전후로 얼마나 달라지는지 확인.
    두 오즈비(OR) 차이가 크면 교란 가능성이 높다는 신호.
    """
    import statsmodels.formula.api as smf

    unadj = smf.logit(f"{outcome} ~ {exposure}", data=df).fit(disp=0)
    adj = smf.logit(f"{outcome} ~ {exposure} + {confounder}", data=df).fit(disp=0)
    return {
        "미보정 OR": round(float(np.exp(unadj.params[exposure])), 3),
        "보정 OR": round(float(np.exp(adj.params[exposure])), 3),
        "해석 가이드": "두 값의 차이가 크거나 방향이 바뀌면 교란 가능성이 높음 — 단순 상관을 인과로 해석하면 안 됨",
    }


# ── 5. 클래스 불균형: 정확도를 믿으면 안 되는지 확인 ──────────────────
def class_balance(df: pd.DataFrame, target_col: str) -> pd.Series:
    return df[target_col].value_counts(normalize=True).round(3)


# ── 6. 데이터 타입별 검정 자동 선택 & 실행 ────────────────────────────
def auto_test(df: pd.DataFrame, col: str, group_col: str) -> dict:
    """
    col의 타입(연속형/범주형)과 정규성에 맞춰 두 그룹(group_col) 간 차이 검정을 자동 선택.
    """
    groups = df[group_col].dropna().unique()
    if len(groups) != 2:
        return {"오류": f"{group_col}의 그룹 수가 {len(groups)}개 — 3개 이상이면 ANOVA/Kruskal-Wallis 별도 검토"}

    g0 = df.loc[df[group_col] == groups[0], col].dropna()
    g1 = df.loc[df[group_col] == groups[1], col].dropna()

    if pd.api.types.is_numeric_dtype(df[col]):
        n0, n1 = min(len(g0), 500), min(len(g1), 500)
        _, p_norm0 = stats.shapiro(g0.sample(n0, random_state=42))
        _, p_norm1 = stats.shapiro(g1.sample(n1, random_state=42))
        if p_norm0 > 0.05 and p_norm1 > 0.05:
            stat, p = stats.ttest_ind(g0, g1, equal_var=False)
            test_name = "t-test (정규성 만족)"
        else:
            stat, p = stats.mannwhitneyu(g0, g1)
            test_name = "Mann-Whitney U (비모수, 정규성 불만족)"
    else:
        ct = pd.crosstab(df[col], df[group_col])
        stat, p, _, _ = stats.chi2_contingency(ct)
        test_name = "카이제곱"

    return {
        "검정": test_name,
        "statistic": round(float(stat), 3),
        "p_value": round(float(p), 4),
        "주의": "p-value만 보지 말고 효과크기·신뢰구간도 함께 볼 것 (표본이 크면 사소한 차이도 유의해짐)",
    }


# ── 7. 분석 기법군 추천 (이론 슬라이드 매핑: 연구질문 → 6개 분석군) ────
def recommend_analysis_family(outcome_type: str = "none", has_time_to_event: bool = False) -> dict:
    """
    outcome_type: "continuous" | "binary" | "categorical_multi" | "none"
    has_time_to_event: 결과가 '사건까지의 시간' 형태인가 (있으면 생존분석 우선)
    이론 시간에 배운 6개 분석군(데이터이해/관계분석/예측/분류/생존/패턴탐색) 중
    연구질문 성격에 맞는 것을 추천. 최종 판단은 연구 질문 자체를 보고 사람이 할 것.
    """
    if has_time_to_event:
        return {"분석군": "생존 분석 (Survival Analysis)",
                "대표기법": ["Kaplan-Meier Curve", "Log-rank Test", "Cox Regression"],
                "활용 예시": "생존율 비교, 재발까지 시간 분석, 위험요인 식별"}
    if outcome_type == "none":
        return {"분석군": "패턴 탐색 (Pattern Discovery)",
                "대표기법": ["K-means", "Hierarchical", "DBSCAN", "PCA", "t-SNE", "UMAP"],
                "활용 예시": "환자 군집 구분, 고차원 데이터 시각화, 잠재 패턴 발견"}
    if outcome_type == "continuous":
        return {"분석군": "예측 모델 개발 (Prediction)",
                "대표기법": ["Linear/Ridge/Lasso Regression", "RandomForest", "XGBoost", "Neural Network"],
                "활용 예시": "생체지표 수치 예측, 치료 반응 연속값 예측"}
    if outcome_type in ("binary", "categorical_multi"):
        return {"분석군": "분류 분석 (Classification)",
                "대표기법": ["Logistic Regression", "RandomForest", "SVM", "Deep Learning"],
                "활용 예시": "질병 유무 예측, 치료 반응군 분류, 예후 등급 분류"}
    return {"분석군": "변수간 관계분석 (Statistical Analysis)부터",
            "대표기법": ["t-test", "ANOVA", "카이제곱", "상관분석"],
            "활용 예시": "그룹 간 차이 검정, 변수 간 연관성 파악"}


if __name__ == "__main__":
    print("analysis_toolkit.py 로드 완료 — 아래 함수 사용 가능:")
    for fn in ["validate_ranges", "missingness_summary", "screen_missing_mechanism",
               "detect_outliers_iqr", "confounder_check", "class_balance", "auto_test"]:
        print(" -", fn)