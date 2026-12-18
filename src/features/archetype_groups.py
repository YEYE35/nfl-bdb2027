"""[컴바인 단독 · 비지도] 포지션을 보지 않고 전체 선수를 묶는 아키타입 (Stage 10).

Stage 5(`archetypes.py`)는 포지션마다 따로 군집을 만들어서 포지션을 **더 잘게 나눈** 라벨이다. 포지션과 나란히 비교하려면
포지션을 모르는 상태에서 만든 묶음이 필요하므로, 계획서(project_plan2) 2.3의 설계대로 Train 선수 전체를 한꺼번에 묶는다.
K를 고르는 근거(BIC · 실루엣 · 최소 인원 · 부트스트랩 안정성)는 Stage 5의 함수와 기준을 그대로 쓴다.
K-Means는 Stage 5처럼 PCA 없이 표준화한 피처에서 바로 묶는다. PCA(80%)는 GMM의 BIC 계산과 2차원 그림에만 쓴다.

계획서와 다른 점은 움직임 피처뿐이다 (`screen_features`가 규칙으로 고른다).
- 계획서는 "전원 보유"를 이유로 `comb_any_*`를 쓴다. 이 값은 스킬 드릴에서 나오는데, 스킬 드릴 52개 중 50개는 한 포지션만 한다.
  그래서 선수의 능력과 드릴의 종류가 섞이고, 포지션을 넣지 않아도 포지션이 새어 들어온다.
  게다가 40야드까지 합친 최댓값이라, 40야드를 안 뛴 선수는 능력과 상관없이 낮게 나온다.
- 대신 모든 포지션이 똑같이 하는 40야드와 점프를 쓴다. 불참 선수(14~18%)의 값은 체격과 나머지 기록으로 추정해 채운다.
- 거의 같은 값(|r| >= 0.9)은 하나만 남긴다: BMI와 체중, 윙스팬과 팔길이

절대 준수 규칙:
- 성과 지표(Z), 경기 기록, 드래프트 결과는 읽지 않는다. 포지션도 군집에는 넣지 않고 다 만든 뒤 비교할 때만 쓴다.
- 스케일러 · 결측 추정 · K-Means는 Train(교차검증에서는 학습 폴드)으로만 `fit`한다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (IterativeImputer를 쓰려면 필요)
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src import config
from src.features.archetypes import ARCHETYPE_FEATURES, _gmm_pca_space, _min_cluster_size, cluster_stability
from src.features.combine_fe import combine_feature_reliability
from src.features.preprocessing import create_or_load_test_split

# 체격은 계획서 2.3의 목록 순서 그대로 본다
BODY_CANDIDATES = ["combine_height", "combine_weight", "hand_size", "arm_length", "wing_span", "bmi", "wing_to_height"]
# 움직임은 물리 축마다 하나만 고른다 (계획서의 "물리 축 대표 선별"). tr40_*는 40야드 트래킹에서 나온 값이다
AXIS_CANDIDATES = {
    "최고속도": ["tr40_smax_mean", "forty"],
    "출발 가속": ["tr40_t5yd_mean", "tr40_t10yd_mean", "ten_yd_split", "tr40_fv_a0", "tr40_fv_tau", "tr40_a_pos_mean"],
    "수직 점프": ["vertical"],
    "수평 점프": ["broad_jump"],
    "방향 전환": ["three_cone", "short_shuttle"],
    "스킬 드릴": ["comb_any_smax_max", "comb_any_a_pos_max", "comb_any_decel_max", "comb_any_a_lat_max", "skill_smax_p90", "skill_a_lat_p90"],
}
PLAN_FEATURES = BODY_CANDIDATES[:5] + AXIS_CANDIDATES["스킬 드릴"][:4] + BODY_CANDIDATES[5:]
BODY_FEATURES = ["combine_height", "combine_weight", "hand_size", "arm_length", "wing_to_height"]
MOVE_FEATURES = ["tr40_smax_mean", "tr40_t10yd_mean", "vertical", "broad_jump"]
GROUP_FEATURES = BODY_FEATURES + MOVE_FEATURES

N_ARCHETYPES = 3                  # `choose_k`의 규칙으로 정한 값
K_RANGE = tuple(range(1, 9))
MAX_MISSING = 0.20                # 결측이 이보다 많으면 쓰지 않는다
MIN_FILL_R2 = 0.30                # 결측을 채울 때, 아는 선수의 값을 체격으로 이만큼은 맞혀야 한다
MAX_DUPLICATE_CORR = 0.90         # 계획서의 중복 제거 기준
MIN_STABILITY = 0.75              # 부트스트랩으로 다시 묶었을 때의 ARI 하한
NAMES = {"A1": "경량 스피드형", "A2": "중간 하이브리드형", "A3": "중량 파워형"}
NAMES_EN = {"A1": "light / fast", "A2": "middle / hybrid", "A3": "heavy / power"}


# =====================================================================
# [데이터: 컴바인 단독] [단계: 입력 피처 선별] 경기 결과를 보지 않는 규칙
# =====================================================================
def drill_overlap(train: pd.DataFrame, trials: pd.DataFrame, min_players: int = 10) -> dict[str, object]:
    """스킬 드릴 값이 포지션끼리 비교할 수 있는 값인지 두 가지로 확인한다.

    1) 두 포지션 이상이 함께 한 드릴이 몇 개인가.
    2) 체중이 비슷한(285~325파운드) OL과 DL의 차이가, 둘 다 하는 공통 측정에서도 나타나는가 (전체 SD 단위).
    """
    pos = train.set_index("nfl_id")["combine_position"]
    s = trials[(trials["drill_family"] == "SKILL_DRILL") & trials["nfl_id"].isin(pos.index)]
    n = s.groupby(["drill_name", s["nfl_id"].map(pos)])["nfl_id"].nunique().unstack(fill_value=0)
    heavy = train[train["combine_weight"].between(285, 325) & train["combine_position"].isin(["OL", "DL"])]
    rows = []
    for c, kind in (("skill_a_lat_p90", "스킬 드릴"), ("comb_any_a_lat_max", "스킬 드릴"), ("skill_smax_p90", "스킬 드릴"), ("tr40_smax_mean", "공통 측정"),
                    ("three_cone", "공통 측정"), ("short_shuttle", "공통 측정"), ("vertical", "공통 측정")):
        g = heavy.groupby("combine_position")[c]
        rows.append({"feature": c, "kind": kind, "DL": round(float(g.mean()["DL"]), 2), "OL": round(float(g.mean()["OL"]), 2),
                     "n_DL": int(g.count()["DL"]), "n_OL": int(g.count()["OL"]), "gap_sd": round(float((g.mean()["DL"] - g.mean()["OL"]) / heavy[c].std()), 2)})
    return {"n_drills": len(n), "n_shared": int(((n >= min_players).sum(axis=1) >= 2).sum()), "same_weight": pd.DataFrame(rows)}


def screen_features(train: pd.DataFrame, trials: pd.DataFrame, n_rep: int = 50) -> pd.DataFrame:
    """입력 후보를 규칙으로 거른다. 경기 결과와 포지션은 보지 않는다.

    1) 포지션마다 다른 드릴로 잰 값(스킬 드릴)은 뺀다. 2) 결측이 20%를 넘으면 뺀다.
    3) 트래킹 값은 40야드 시도끼리의 신뢰도가 0.5 이상이어야 한다.
    4) 결측이 있으면, 아는 선수의 값을 체격으로 맞혔을 때 R²가 0.3 이상이어야 한다(그래야 불참 선수를 엉뚱한 곳에 두지 않는다).
    5) 물리 축마다 신뢰도가 가장 높은 하나만 쓴다. 6) 같은 종류(체격끼리, 움직임끼리)에서 |r| >= 0.9이면 먼저 고른 것만 남긴다.
    """
    everyone = train.assign(combine_position="ALL")
    rel = combine_feature_reliability(trials, everyone, n_rep=n_rep).set_index("feature")["reliability"]
    corr = train[BODY_CANDIDATES + [c for v in AXIS_CANDIDATES.values() for c in v]].corr().abs()
    cv = KFold(config.CV_N_SPLITS, shuffle=True, random_state=config.SEED)

    def row(c, axis):
        ok = train[c].notna()
        fill = np.nan if ok.all() else float(cross_val_score(BayesianRidge(), train.loc[ok, BODY_FEATURES], train.loc[ok, c], cv=cv, scoring="r2").mean())
        return {"feature": c, "axis": axis, "missing": round(float(1 - ok.mean()), 3), "reliability": rel.get(c, np.nan), "fill_r2": round(fill, 2)}

    rows, body, move = [], [], []
    for c in BODY_CANDIDATES:
        dup = [k for k in body if corr.loc[c, k] >= MAX_DUPLICATE_CORR]
        body += [] if dup else [c]
        rows.append(row(c, "체격") | {"decision": f"{dup[0]}와 겹침 (|r|={corr.loc[c, dup[0]]:.2f})" if dup else "사용"})
    for axis, cols in AXIS_CANDIDATES.items():
        block = [row(c, axis) for c in cols]
        for r in block:
            dup = [k for k in move if corr.loc[r["feature"], k] >= MAX_DUPLICATE_CORR]
            r["decision"] = ("포지션마다 다른 드릴" if axis == "스킬 드릴" else
                             "결측이 많음" if r["missing"] > MAX_MISSING else
                             "신뢰도 부족" if r["reliability"] < config.CORE_MIN_RELIABILITY else
                             "불참 선수의 값을 채울 수 없음" if r["fill_r2"] < MIN_FILL_R2 else
                             f"{dup[0]}와 겹침 (|r|={corr.loc[r['feature'], dup[0]]:.2f})" if dup else "")
        left = [r for r in block if not r["decision"]]
        if left:
            best = max(left, key=lambda r: np.nan_to_num(r["reliability"]))
            for r in left:
                r["decision"] = "사용" if r is best else f"같은 축의 {best['feature']}를 사용"
            move.append(best["feature"])
        rows += block
    if body + move != GROUP_FEATURES:
        raise AssertionError(f"규칙으로 고른 피처가 GROUP_FEATURES와 다릅니다: {body + move}")
    return pd.DataFrame(rows)


# =====================================================================
# [데이터: 컴바인 단독] [단계: 군집 모델] RobustScaler -> 결측 추정 -> K-Means (Train-fit)
# =====================================================================
class ArchetypeAssigner(BaseEstimator, TransformerMixin):
    """전체 선수로 아키타입을 학습하고 `archetype` 열을 붙인다. Pipeline 맨 앞에 넣으면 폴드마다 다시 학습한다.

    40야드나 점프에 불참한 선수의 값은 체격과 나머지 기록으로 추정한다(`IterativeImputer`, 포지션은 쓰지 않는다).
    라벨은 군집의 평균 체중 순서(A1이 가장 가벼움)로 매겨, 폴드가 바뀌어도 같은 이름이 같은 유형을 가리킨다.
    """

    def __init__(self, k: int = N_ARCHETYPES, feature_cols: list[str] | None = None, n_init: int = 20):
        self.k = k
        self.feature_cols = feature_cols
        self.n_init = n_init

    def fit(self, X: pd.DataFrame, y=None) -> "ArchetypeAssigner":
        self.cols_ = list(self.feature_cols or GROUP_FEATURES)
        self.prep_ = Pipeline([("scale", RobustScaler()), ("fill", IterativeImputer(max_iter=20, random_state=config.SEED))]).fit(X[self.cols_])
        self.kmeans_ = KMeans(self.k, n_init=self.n_init, random_state=config.SEED).fit(self.prep_.transform(X[self.cols_]))
        weight = X["combine_weight"].groupby(self.kmeans_.labels_).mean()
        self.order_ = {int(old): f"A{new + 1}" for new, old in enumerate(weight.sort_values().index)}
        return self

    def embed(self, X: pd.DataFrame) -> np.ndarray:
        """군집을 만든 공간(스케일을 맞추고 결측을 채운 피처)에서의 좌표."""
        return self.prep_.transform(X[self.cols_])

    def label(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.kmeans_.predict(self.embed(X)), index=X.index).map(self.order_).rename("archetype")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(archetype=self.label(X))


# =====================================================================
# [데이터: 컴바인 단독] [단계: K 선택]
# =====================================================================
def choose_k(train: pd.DataFrame, n_boot: int = 50) -> tuple[pd.DataFrame, int]:
    """K별 근거 표와 고른 K. 규칙: 최소 인원과 안정성을 지키는 K 가운데 GMM의 BIC가 가장 작은 것.

    - BIC는 공분산 4종(full · tied · diag · spherical) 중 가장 작은 값이다. K = 1이 가장 작으면 나뉠 덩어리가 없다는 뜻이다.
    - 최소 인원은 Train의 10%(41명)다. 묶음마다 중앙값을 구해 결측을 채우고 평균을 빼야 하기 때문이다.
    """
    X = ArchetypeAssigner().fit(train).embed(train)
    P = _gmm_pca_space(X)      # 공분산까지 추정하는 GMM은 9차원에서 바로 적합하기에 인원이 모자란다
    rows = []
    for k in K_RANGE:
        bic = {}
        for cov in ("full", "tied", "diag", "spherical"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bic[cov] = GaussianMixture(k, covariance_type=cov, n_init=10, reg_covar=1e-4, random_state=config.SEED).fit(P).bic(P)
        best = min(bic, key=bic.get)
        row = {"k": k, "gmm_bic": round(bic[best], 1), "gmm_cov": best}
        if k > 1:
            lab = KMeans(k, n_init=20, random_state=config.SEED).fit_predict(X)
            row |= {"silhouette": round(float(silhouette_score(X, lab)), 3), "min_size": int(np.bincount(lab).min()),
                    "stability_ari": round(cluster_stability(X, k, n_boot=n_boot)[0], 2)}
        rows.append(row)
    t = pd.DataFrame(rows)
    t["eligible"] = (t["k"] == 1) | ((t["min_size"] >= _min_cluster_size(len(train))) & (t["stability_ari"] >= MIN_STABILITY))
    k = int(t.loc[t[t["eligible"]]["gmm_bic"].idxmin(), "k"])
    return t, k


# =====================================================================
# [데이터: 컴바인 단독] [단계: 검증] 흔들림 · 공식 포지션과 비교
# =====================================================================
def _labels_with(train: pd.DataFrame, cols: list[str], k: int = N_ARCHETYPES, scaler=None, filler=None, pca=False, gmm=False) -> np.ndarray:
    X = (scaler or RobustScaler()).fit_transform(train[cols])
    X = (filler or IterativeImputer(max_iter=20, random_state=config.SEED)).fit_transform(X) if np.isnan(X).any() else X
    X = _gmm_pca_space(X) if pca else X
    if gmm:
        return GaussianMixture(k, covariance_type="tied", n_init=10, reg_covar=1e-4, random_state=config.SEED).fit_predict(X)
    return KMeans(k, n_init=20, random_state=config.SEED).fit_predict(X)


def design_sensitivity(train: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """설계를 하나씩 바꿔 다시 묶었을 때 지금 라벨과 얼마나 같은지 (ARI: 1 = 같음, 0 = 우연)."""
    complete = train[GROUP_FEATURES].notna().all(axis=1)
    runs = {
        "PCA(80%) 공간에서 묶음": dict(cols=GROUP_FEATURES, pca=True),
        "RobustScaler 대신 StandardScaler": dict(cols=GROUP_FEATURES, scaler=StandardScaler()),
        "결측을 KNN으로 채움": dict(cols=GROUP_FEATURES, filler=KNNImputer(n_neighbors=10)),
        "K-Means 대신 GMM(tied, PCA 80%)": dict(cols=GROUP_FEATURES, pca=True, gmm=True),
        "출발 가속 제외": dict(cols=[c for c in GROUP_FEATURES if c != "tr40_t10yd_mean"]),
        "계획서 입력 그대로 (comb_any 포함 11개)": dict(cols=PLAN_FEATURES),
        "40야드·점프 대신 스킬 드릴": dict(cols=BODY_FEATURES + ["skill_smax_p90", "skill_a_lat_p90"]),
        "Stage 5의 11개 피처": dict(cols=ARCHETYPE_FEATURES),
        "체격만 (움직임 제외)": dict(cols=BODY_FEATURES),
        "체중 하나만": dict(cols=["combine_weight"]),
    }
    rows = []

    def add(name, other):
        w = train["combine_weight"].groupby(np.asarray(other)).mean().rank().astype(int)
        same = (pd.Series(np.asarray(other), index=train.index).map(w).map(lambda i: f"A{i}") == labels).mean()
        rows.append({"change": name, "ari": round(adjusted_rand_score(labels, other), 2), "same_label": round(float(same), 2)})

    for name, kw in runs.items():
        add(name, _labels_with(train, **kw))
    add(f"전부 측정한 선수 {int(complete.sum())}명으로만 학습", ArchetypeAssigner().fit(train[complete]).label(train))
    return pd.DataFrame(rows).sort_values("ari", ascending=False).reset_index(drop=True)


def refit_agreement(train: pd.DataFrame, labels: pd.Series, k: int = N_ARCHETYPES) -> pd.DataFrame:
    """일부 선수로만 학습해 **처음 보는 선수**에게 붙인 라벨이 전체로 만든 라벨과 같은 비율."""
    rows = []
    for year in sorted(train["draft_year"].unique()):
        out = train["draft_year"] == year
        new = ArchetypeAssigner(k).fit(train[~out]).label(train[out])
        rows.append({"check": "연도", "held_out": f"{year}년 선수", "n": int(out.sum()), "same_label": round(float((new == labels[out]).mean()), 3)})
    same = []
    for tr, va in cv_splitter().split(train, train["combine_position"]):
        same.append((ArchetypeAssigner(k).fit(train.iloc[tr]).label(train.iloc[va]) == labels.iloc[va]).mean())
    rows.append({"check": "5×5 교차검증", "held_out": "검증 폴드", "n": len(train), "same_label": round(float(np.mean(same)), 3)})
    return pd.DataFrame(rows)


def cv_splitter() -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(n_splits=config.CV_N_SPLITS, n_repeats=config.CV_N_REPEATS, random_state=config.SEED)


COMPARE_FEATURES = {
    "combine_weight": "체중", "combine_height": "키", "arm_length": "팔길이", "hand_size": "손 크기", "tr40_smax_mean": "40야드 최고속도", "tr40_t10yd_mean": "출발 후 10야드",
    "vertical": "수직 점프", "broad_jump": "제자리멀리뛰기", "three_cone": "3콘", "short_shuttle": "20야드 셔틀", "bench_reps": "벤치프레스",
}


def compare_homogeneity(train: pd.DataFrame) -> pd.DataFrame:
    """묶음의 평균만으로 처음 보는 선수의 컴바인 값을 얼마나 맞히는지 (교차검증 R²). 클수록 묶음 안이 비슷하다.

    `used`가 참인 피처는 군집을 만들 때 쓴 값이라 아키타입에 유리하다. 쓰지 않은 드릴에서의 비교가 공정하다.
    `weight3`은 체중만으로 세 등급을 만든 것이다. 아키타입이 체중 등급보다 나은지 본다. 세부 포지션은 참고용이다.
    """
    def weight_tier(tr, va):
        km = KMeans(N_ARCHETYPES, n_init=20, random_state=config.SEED).fit(tr[["combine_weight"]])
        return km.labels_, km.predict(va[["combine_weight"]])

    def arche(k):
        def f(tr, va):
            a = ArchetypeAssigner(k).fit(tr)
            return a.label(tr).to_numpy(), a.label(va).to_numpy()
        return f

    groups = {"position": lambda tr, va: (tr["combine_position"].to_numpy(), va["combine_position"].to_numpy()), "archetype": arche(N_ARCHETYPES),
              "archetype_k5": arche(5), "weight3": weight_tier, "sub_position": lambda tr, va: (tr["sub_position"].to_numpy(), va["sub_position"].to_numpy())}
    score = {g: {c: [] for c in COMPARE_FEATURES} for g in groups}
    for i, j in cv_splitter().split(train, train["combine_position"]):
        tr, va = train.iloc[i], train.iloc[j]
        for g, f in groups.items():
            a, b = f(tr, va)
            for c in COMPARE_FEATURES:
                y, yv = tr[c].to_numpy(float), va[c].to_numpy(float)
                mean = pd.Series(y).groupby(a).mean()
                pred = pd.Series(b).map(mean).fillna(np.nanmean(y)).to_numpy()
                ok = np.isfinite(yv)
                score[g][c].append(1 - ((yv - pred)[ok] ** 2).sum() / ((yv[ok] - np.nanmean(y)) ** 2).sum())
    rows = []
    for c, ko in COMPARE_FEATURES.items():
        d = np.array(score["archetype"][c]) - np.array(score["position"][c])
        se = float(np.sqrt((1 / len(d) + 1 / (config.CV_N_SPLITS - 1)) * d.var(ddof=1)))   # Nadeau–Bengio 보정
        verdict = "아키타입" if d.mean() > 2 * se else "포지션" if d.mean() < -2 * se else "차이 없음"
        rows.append({"feature": c, "label": ko, "used": c in GROUP_FEATURES, "n": int(train[c].notna().sum()),
                     **{g: round(float(np.mean(score[g][c])), 3) for g in groups}, "delta": round(float(d.mean()), 3), "se": round(se, 3), "better": verdict})
    return pd.DataFrame(rows)


def describe(train: pd.DataFrame, labels: pd.Series) -> dict[str, pd.DataFrame]:
    """유형별 평균과 공식 포지션 · 세부 포지션 교차표."""
    cols = list(dict.fromkeys([*COMPARE_FEATURES, "wing_to_height", "forty"]))
    prof = train.groupby(labels)[cols].mean().round(2)
    prof.insert(0, "n", labels.value_counts())
    prof.insert(0, "name", pd.Series(NAMES))
    return {"profile": prof, "by_position": pd.crosstab(train["combine_position"], labels).reindex(config.POSITION_GROUPS),
            "by_sub_position": pd.crosstab([train["combine_position"], train["sub_position"]], labels)}


def check_labels_use_only_combine(train: pd.DataFrame, labels: pd.Series, seed: int = config.SEED) -> bool:
    """입력 9개를 뺀 모든 열(포지션 · 드래프트 · 경기 기록)을 선수끼리 뒤섞어도 라벨이 그대로인지 확인한다."""
    rng = np.random.default_rng(seed)
    other = [c for c in train.columns if c not in GROUP_FEATURES]
    shuffled = train.copy()
    shuffled[other] = train[other].iloc[rng.permutation(len(train))].to_numpy()
    pd.testing.assert_series_equal(labels, ArchetypeAssigner().fit(shuffled).label(shuffled))
    return True


# =====================================================================
# [단계: 그림] 보고서용 (영문 라벨: 한글 폰트가 없는 환경에서도 깨지지 않게)
# =====================================================================
def plot_archetypes(train: pd.DataFrame, model: ArchetypeAssigner, labels: pd.Series, save: bool = True):
    """왼쪽: 주성분 1·2 위의 아키타입과 포지션 중심, 오른쪽: 공식 포지션이 아키타입으로 어떻게 나뉘는가."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, muted = "#191919", "#666666"
    colors = {"A1": "#257de0", "A2": "#f47230", "A3": "#00b894"}
    pca = PCA(2, svd_solver="full").fit(model.embed(train))
    P = pca.transform(model.embed(train))
    P = P * np.sign([np.corrcoef(P[:, 0], train["combine_weight"])[0, 1], np.corrcoef(P[:, 1], train["wing_to_height"])[0, 1]])   # 주성분의 부호를 고정
    var = pca.explained_variance_ratio_
    fig, (ax, hx) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.25, 1])
    for a, color in colors.items():
        m = (labels == a).to_numpy()
        ax.scatter(P[m, 0], P[m, 1], s=34, color=color, edgecolor="white", lw=0.8, label=f"{a} {NAMES_EN[a]} (n={m.sum()})")
    for pos, idx in train.reset_index(drop=True).groupby("combine_position").groups.items():
        x, y = np.median(P[idx], axis=0)
        ax.text(x, y + {"DB": 0.2, "WR": -0.2}.get(pos, 0), pos, fontsize=10, weight="bold", color=ink, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=muted, lw=0.8, alpha=0.9))
    ax.set_xlabel(f"PC1 ({var[0]:.0%}): right = bigger and slower", color=muted)
    ax.set_ylabel(f"PC2 ({var[1]:.0%}): up = longer arms, better jumps", color=muted)
    ax.set_title("Players by archetype (boxes: median of each position)", loc="left", fontsize=10, color=ink)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)

    tab = pd.crosstab(train["combine_position"], labels).reindex(["DB", "WR", "TE", "DL", "OL"])
    share = tab.div(tab.sum(axis=1), axis=0)
    hx.imshow(share, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#257de0"]), vmin=0, vmax=1.15, aspect="auto")
    for i, p in enumerate(tab.index):
        for j, a in enumerate(tab.columns):
            v = share.loc[p, a]
            hx.text(j, i, f"{tab.loc[p, a]}\n({v:.0%})", ha="center", va="center", fontsize=9, color="white" if v > 0.8 else ink)
    hx.set_xticks(range(tab.shape[1]), [f"{a}\n{NAMES_EN[a]}" for a in tab.columns])
    hx.set_yticks(range(len(tab)), [f"{p} (n={tab.loc[p].sum()})" for p in tab.index])
    hx.set_title("Official position split into archetypes (row %)", loc="left", fontsize=10, color=ink)
    hx.tick_params(length=0)
    for s in hx.spines.values():
        s.set_visible(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for x in (ax, hx):
        x.tick_params(colors=muted, labelsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(config.fig_path(10, "archetype_groups"), dpi=config.FIG_DPI)
    return fig


def run_archetype_groups(save: bool = True) -> dict[str, object]:
    """피처 선별 -> K 선택 -> 라벨 -> 검증을 차례로 실행하고 표와 라벨을 저장한다 (Train 선수만)."""
    config.ensure_dirs()
    train, _ = create_or_load_test_split(pd.read_parquet(config.PROCESSED_FILES["master_player_table"]))
    trials = pd.read_parquet(config.PROCESSED_FILES["combine_trials"])
    overlap = drill_overlap(train, trials)
    screen = screen_features(train, trials)
    k_table, k = choose_k(train)
    if k != N_ARCHETYPES:
        raise AssertionError(f"규칙으로 고른 K={k}가 N_ARCHETYPES={N_ARCHETYPES}와 다릅니다")
    model = ArchetypeAssigner().fit(train)
    labels = model.label(train)
    out = {"train": train, "model": model, "labels": labels, "overlap": overlap, "screen": screen, "k_table": k_table, **describe(train, labels),
           "sensitivity": design_sensitivity(train, labels), "refit": refit_agreement(train, labels), "homogeneity": compare_homogeneity(train)}
    if save:
        for name in ("screen", "k_table", "sensitivity", "refit", "homogeneity"):
            out[name].to_csv(config.TABLES_DIR / f"10_{name}.csv", index=False)
        for name in ("profile", "by_position", "by_sub_position"):
            out[name].to_csv(config.TABLES_DIR / f"10_{name}.csv")
        dist = np.sort(model.kmeans_.transform(model.embed(train)), axis=1)
        pd.DataFrame({"nfl_id": train["nfl_id"], "archetype": labels, "archetype_name": labels.map(NAMES),
                      "margin": ((dist[:, 1] - dist[:, 0]) / dist[:, 1]).round(3)}).to_parquet(config.PROCESSED_DIR / "archetype_groups_train.parquet", index=False)
        import matplotlib.pyplot as plt

        plt.close(plot_archetypes(train, model, labels))
    print(f"[확인된 결과] 아키타입 {k}개 (Train {len(train)}명): " + ", ".join(f"{a} {NAMES[a]} {n}명" for a, n in labels.value_counts().sort_index().items()))
    return out


if __name__ == "__main__":
    run_archetype_groups()
