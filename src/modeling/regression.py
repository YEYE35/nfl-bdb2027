"""[컴바인 → 경기] Stage 6 — 회귀: 드래프트 전 정보로 루키 시즌 경기 내 운동능력 예측.

질문 Q2: 컴바인 트래킹 데이터는 전통 측정치(체격·드릴 기록)를 넘어서는 예측력을 주는가?

입력: Stage 4 `master_player_table`(Train 분할만) + Stage 2 `combine_trials` + Stage 3 `game_play_peaks`
산출: reports/tables/6_*.csv, reports/figures/6_*.png

절대 규칙:
- **Test 102명은 이 모듈에서 열지 않는다.** 모든 수치는 Train 안의 5×5 층화 CV(Stage 4와 같은 25개 폴드)다.
  최종 평가는 `final_test.py`에서 Stage 7·5단계와 함께 딱 한 번만 한다.
- 전처리·타깃 중심화·하이퍼파라미터 선택·Stacking 블렌더는 모두 바깥 폴드의 학습 부분에서만 한다 (중첩 CV).
- 드래프트 결과 컬럼은 입력에 넣지 않는다 (`config.DRAFT_FORBIDDEN_FEATURE_COLS`).

실행 전에 정한 규칙 (계획서 수정판):
- 타깃은 주 `g_smax_top5pct_mean`, 보조 `g_amax_p99`. 계획서의 `g_smax_top5mean`은 출전량 편향 때문에 Stage 3에서 교체됐다.
- 특징 집합은 계획서대로 FS-A 전통 측정치(`FS-Trad`) / FS-B 트래킹 파생만(`FS-Track`) / FS-C 둘 다(`FS-Combo`) /
  FS-D C + NGS 점수(`FS-Combo+NGS`)다. Stage 4의 `FS-Core`·`FS-Phys`·`FS-Biomech`도 함께 본다.
- 트래킹의 효과는 **A → C**로 재고, 나이·물리 지수까지 아는 상태의 `FS-Phys → FS-Biomech`로 한 번 더 확인한다.
- 기준선은 포지션 평균, **하위 포지션 평균**, 40야드 단일 선형회귀 세 가지다.
- 대표 지표는 포지션 내부 R²(`r2_within_pos`)이고, 하위 포지션 내부 R²(`r2_within_sub`)를 항상 함께 본다.
- 같은 폴드의 짝지은 차이가 보정 표준오차(Nadeau–Bengio)의 2배를 넘을 때만 "우위"다.
- 기준 모델은 처음 정한 `FS-Trad + Ridge`(포지션 차이를 빼지 않은 것) 그대로다. 결과를 보고 기준을 바꾸지 않기 위해서다.
  포지션 차이를 뺀 같은 모델(`FS-Trad | ridge+c`)도 사다리에 나란히 둔다.
- 결측 처리는 포지션 중앙값으로 고정하고(Stage 4에서 3종 차이 없음), 최종 후보에서만 3종을 비교한다.
- 다항 특징은 열이 폭발하지 않도록 FS-Trad에만 쓴다.

포지션 차이 빼기 (모델 이름 뒤 표시):
- 없음 : X와 y를 그대로 학습한다. 기준 모델과 기준선에만 쓴다.
- `+c` : X에서 포지션 중앙값을, y에서 포지션 평균을 빼고 학습한 뒤 y 평균을 다시 더한다. 모든 후보 모델의 기본값이다.
- `+s` : 같은 일을 하위 포지션으로 한다. `sub_position`은 NFL 등록 포지션(드래프트 이후 정보)에서 만든 값이라
  예측 모델에는 쓰지 않고, "하위 포지션을 이미 알 때 무엇이 더해지는가"를 설명할 때만 쓴다.
- `*`  : 정규시즌 노출이 부족해 평가에서 빠진 선수를 프리시즌 포함 기록으로 **학습에만** 추가한다 (`preseason_rows`).
2026-12-18 이전 판은 `+c`·`+s`에서 y만 빼고 X는 그대로 뒀다. X에 남은 포지션 차이 때문에 선형 계수가 0 쪽으로 눌렸다.
`@median`·`@knn`·`@mice`가 붙으면 결측 처리 방식을 지정한 것이다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.stats import loguniform, uniform
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, KernelPCA
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src import config
from src.features.archetypes import ArchetypeFeaturizer, FortyCurveFPCA
from src.features.game_targets import RelativeTargetEncoder, _top_percent_mean, relative_label_base
from src.features.preprocessing import (
    ZSCORE_CORE_COLS,
    WithinGroupCenterer,
    WithinGroupMedianImputer,
    WithinGroupZScoreAdder,
    _MatrixBlockPreprocessor,
    _paired_vs_baseline,
    _within_group_r2,
    create_or_load_test_split,
    get_feature_columns,
)

# =====================================================================
# [단계: 실험 정의] 타깃 · 피처 세트 · 모델 사다리
# =====================================================================
PRIMARY_TARGET, SECONDARY_TARGET = "g_smax_top5pct_mean", "g_amax_p99"
MAIN_TARGETS = (PRIMARY_TARGET, SECONDARY_TARGET)
TARGETS: dict[str, str] = {
    "g_smax_top5pct_mean": "최고속도",
    "g_amax_p99": "최대 가속도 크기",
    "g_accel_tan_p99": "추진 가속",
    "g_decel_tan_p99": "제동 감속",
    "g_centripetal_p99": "횡가속",
}
BASELINE = "FS-Trad | ridge"

BODY, OFFICIAL = list(config.BODY_COLS), list(config.BODY_COLS) + list(config.DRILL_COLS)
SKILL = ["skill_smax_max", "skill_a_pos_max", "skill_decel_max", "skill_a_lat_max"]
FORCE_VELOCITY = ["tr40_fv_vmax", "tr40_fv_tau"]
META = ["draft_age", "is_power5"]
POS, SUB = ["combine_position"], ["combine_position", "sub_position"]
NGS = list(config.NGS_COLS)
# 트래킹에서만 나온 피처: 40야드 곡선 요약(tr40_*)과 스킬 드릴(skill_*). comb_any_*는 이 둘의 사본이라 뺀다
TRACKING = [c for c in get_feature_columns("FS-Biomech")[0] if c.startswith(("tr40_", "skill_"))]

FPCA = [f"fpca_pc{i + 1}" for i in range(config.FPCA_N_COMPONENTS)]

# num: 수치 피처, cat: 원핫할 범주, fpca / arch: 폴드마다 다시 학습하는 파생 피처, z: 포지션·코호트 Z-score 추가 여부
FEATURE_SETS: dict[str, dict] = {
    "Forty": dict(num=["forty"], plain=True),                      # 계획서 기준선 (ii): 40야드 하나만
    "FS-Forty": dict(num=["forty"], cat=POS),                      # 40야드 + 포지션
    "FS-Body": dict(num=BODY, cat=POS),
    # 계획서의 네 집합
    "FS-Trad": dict(num=get_feature_columns("FS-Trad")[0], cat=POS),                         # FS-A 전통 측정치
    "FS-Track": dict(num=TRACKING, cat=POS),                                   # FS-B 트래킹 파생만
    "FS-Combo": dict(num=OFFICIAL + TRACKING, cat=POS),                        # FS-C = A + B
    "FS-Combo+NGS": dict(num=OFFICIAL + TRACKING + NGS, cat=POS),              # FS-D = C + NGS (벤치마크)
    "FS-Combo+Meta": dict(num=OFFICIAL + TRACKING + META, cat=POS),            # C + 나이·파워5 (Stage 7)
    # Stage 4의 집합: 나이·물리 지수·결측 여부까지 포함. Biomech = Phys + 트래킹, Core = A + 나이·학교 + 신뢰도로 고른 트래킹 5개
    "FS-Core": dict(num=get_feature_columns("FS-Core")[0], cat=POS),
    "FS-Phys": dict(num=get_feature_columns("FS-Phys")[0], cat=POS),
    "FS-Biomech": dict(num=get_feature_columns("FS-Biomech")[0], cat=POS),
    # 표본이 작아 피처 60개가 부담일 수 있으므로, 중복을 뺀 작은 짝도 같은 원칙(뒤 = 앞 + 트래킹)으로 만든다
    "Phys-sel": dict(num=OFFICIAL + META, cat=POS),
    "Biomech-sel": dict(num=OFFICIAL + META + SKILL + FORCE_VELOCITY, cat=POS),
    # FS-Trad에 블록 하나씩
    "Trad+Sub": dict(num=OFFICIAL, cat=SUB),                       # 진단용: 드래프트 이후 정보라 최종 모델 후보가 아니다
    "Trad+Meta": dict(num=OFFICIAL + META, cat=POS),
    "Trad+Skill": dict(num=OFFICIAL + SKILL, cat=POS),
    "Trad+FV": dict(num=OFFICIAL + FORCE_VELOCITY, cat=POS),
    "Trad+NGS": dict(num=OFFICIAL + NGS, cat=POS),
    "Trad+Age": dict(num=OFFICIAL + ["draft_age"], cat=POS),
    "Trad+School": dict(num=OFFICIAL + ["is_power5"], cat=POS),
    "Trad+Miss": dict(num=OFFICIAL + ["n_missing_drills", "did_forty", "did_agility_any", "did_bench"], cat=POS),
    "Trad+FPCA": dict(num=OFFICIAL + FPCA, cat=POS, fpca=True),  # 계획서의 trk_forty_pc*: 40야드 속도 곡선의 주성분 점수
    "Trad+Arch": dict(num=OFFICIAL, cat=POS, arch=True),
    # 비선형 모델용 작은 집합: 특징이 많으면 거리·곱 특징이 잡음에 묻히므로 속도·가속·질량·나이 하나씩만 둔다
    "FS-Mini": dict(num=["combine_weight", "forty", "tr40_fv_tau", "draft_age"], cat=POS, z=False),
    # 해석용: 같은 정보의 사본(Z-score)이 없어야 중요도가 쪼개지지 않는다
    "Interp": dict(num=OFFICIAL + META + SKILL + FORCE_VELOCITY, cat=POS, z=False),
}
PLAN_NAMES = {"FS-Trad": "FS-A", "FS-Track": "FS-B", "FS-Combo": "FS-C", "FS-Combo+NGS": "FS-D"}
PLAN_SETS, STAGE4_SETS = list(PLAN_NAMES), ["FS-Core", "FS-Phys", "FS-Biomech"]
BLOCK_SETS = ["Trad+Sub", "Trad+Meta", "Trad+Skill", "Trad+FV", "Trad+FPCA", "Trad+Arch"]
TRACKING_PAIRS = {
    "계획서 (FS-A → FS-C)": ("FS-Trad", "FS-Combo"), "나이·물리 지수 포함 (Phys → Biomech)": ("FS-Phys", "FS-Biomech"),
    "작은 세트": ("Phys-sel", "Biomech-sel"),
}
TRACKING_MODELS = ["ridge+c", "rf+c", "multirf+c*"]

LADDER = ["linear+c", "ridge+c", "lasso+c", "enet+c", "svrlin+c", "svr+c", "svrpoly+c", "tree+c", "rf+c", "gb+c", "stack"]
MODEL_LABELS = {
    "linear": "Linear", "ridge": "Ridge", "lasso": "Lasso", "enet": "Elastic Net", "poly": "Poly(2)+Ridge",
    "svrlin": "SVR linear", "svr": "SVR RBF", "svrpoly": "SVR polynomial", "tree": "Decision Tree", "rf": "Random Forest",
    "gb": "Gradient Boosting", "stack": "Stacking", "multirf": "Multi-output RF", "vote": "Average of two models",
}
STACK_MEMBERS = ("ridge+c", "rf+c", "svr+c")
# 최종 모델 = 성격이 다른 두 모델의 예측 평균: 전통 측정치의 Ridge + 트래킹까지 쓰는 다중출력 랜덤포레스트
# 둘 다 드래프트 전 정보만 쓴다 (예전 판의 FS-Biomech + 하위 포지션 조합을 대체)
VOTE_SET, VOTE_MEMBERS = "FS-Trad & FS-Combo", (("FS-Trad", "ridge+c"), ("FS-Combo", "multirf+c"))
FINAL_MODEL = f"{VOTE_SET} | vote*"
NATIVE_NAN = {"tree", "rf", "multirf"}  # 결측을 직접 다루는 모델 (그 외에는 포지션 중앙값 대치 + RobustScaler)

CENTER_GROUP = {"": None, "+c": "combine_position", "+s": "sub_position"}
MEAN_MODELS = {"position_mean": "combine_position", "sub_position_mean": "sub_position"}


def _split_name(model: str) -> tuple[str, str, str | None]:
    """'svr+c@knn' -> ('svr', '+c', 'knn')"""
    model, _, imputer = model.partition("@")
    kind, suffix = (model[:-2], model[-2:]) if model[-2:] in ("+c", "+s") else (model, "")
    return kind, suffix, imputer or None


def _spec_name(spec: tuple[str, str]) -> str:
    return spec[0] if spec[0] in MEAN_MODELS else f"{spec[0]} | {spec[1]}"


def _forty_curves() -> pd.DataFrame:
    """40야드 속도 곡선 표. 캐시 데코레이터를 붙이면 `python -m`으로 실행할 때 병렬 작업자에게 전달되지 않는다."""
    return pd.read_parquet(config.PROCESSED_FILES["combine_forty_curves"])


def build_matrix_pipeline(feature_set: str, trials: pd.DataFrame, imputer: str = "group_median", center: str | None = None) -> Pipeline:
    """피처 세트 이름 → 전처리 Pipeline. Stage 4 부품을 그대로 쓰며 fit은 학습 폴드에서만 한다.

    imputer="none"이면 결측을 남기고 스케일링도 하지 않는다 (트리용).
    center에 그룹 열 이름을 주면 수치 피처에서 학습 폴드의 그룹 중앙값을 먼저 뺀다.
    """
    fs = FEATURE_SETS[feature_set]
    num, cat = list(fs["num"]), list(fs.get("cat", []))
    hit = set(num + cat) & set(config.DRAFT_FORBIDDEN_FEATURE_COLS)
    assert not hit, f"드래프트 결과 컬럼이 입력에 포함됨: {hit}"
    if fs.get("plain"):  # 범주·스케일링 없이 수치 열만
        return Pipeline([
            ("impute", WithinGroupMedianImputer(num)),
            ("select", ColumnTransformer([("num", "passthrough", num)])),
        ])
    steps = [("center", WithinGroupCenterer(num, center))] if center else []
    if fs.get("fpca"):
        steps.append(("fpca", FortyCurveFPCA(_forty_curves(), trials)))
    if fs.get("arch"):
        steps.append(("arch", ArchetypeFeaturizer()))
        # 폴드에서 만들어지지 않은 군집 열은 전처리기가 알아서 무시한다
        num += [f"arch_{p}_A{c + 1}" for p in config.POSITION_GROUPS for c in range(max(config.ARCHETYPE_K_RANGE))]
    z_cols = [c for c in ZSCORE_CORE_COLS if c in num]
    if z_cols and fs.get("z", True):
        steps.append(("group_z", WithinGroupZScoreAdder(value_cols=z_cols)))
    native = imputer == "none"
    steps.append(("matrix", _MatrixBlockPreprocessor(
        num_cols=num, cat_cols=cat, mode="tree" if native else "linear",
        imputer=imputer, scaler="none" if native else "robust",
    )))
    return Pipeline(steps)


# =====================================================================
# [단계: 모델] 하이퍼파라미터를 학습 폴드 안에서만 고르는 추정기
# =====================================================================
class OOBForest(BaseEstimator, RegressorMixin):
    """OOB(뽑히지 않은 표본) 오차로 하이퍼파라미터를 고르는 랜덤포레스트. 안쪽 CV보다 약 5배 빠르다."""

    GRID = [(mf, leaf) for mf in (0.2, 0.5) for leaf in (5, 15)]

    def fit(self, X, y, sample_weight=None):
        best = np.inf
        for mf, leaf in self.GRID:
            rf = RandomForestRegressor(
                n_estimators=200, max_features=mf, min_samples_leaf=leaf,
                oob_score=True, random_state=config.SEED, n_jobs=1,
            ).fit(X, y, sample_weight=sample_weight)
            mse = float(np.average((y - rf.oob_prediction_) ** 2, weights=sample_weight))
            if mse < best:
                best, self.model_, self.best_params_ = mse, rf, {"max_features": mf, "min_samples_leaf": leaf}
        return self

    def predict(self, X):
        return self.model_.predict(X)


class BoostCV(BaseEstimator, RegressorMixin):
    """안쪽 CV로 조기 종료 지점(나무 수)과 깊이를 고르는 GradientBoosting (subsample 0.7).

    sklearn 내장 조기 종료는 학습 데이터 일부를 검증용으로 떼어 내야 해서 218명에서는 아깝다.
    대신 안쪽 5-fold의 평균 오차가 가장 낮은 나무 수를 찾고, 학습 폴드 전체로 그만큼만 다시 학습한다.
    """

    N_MAX = 250

    def __init__(self, cv=None, depths=(1, 3)):
        self.cv, self.depths = cv, depths

    def _make(self, n, depth):
        return GradientBoostingRegressor(
            n_estimators=n, max_depth=depth, learning_rate=0.05, subsample=0.7,
            max_features=0.5, min_samples_leaf=10, random_state=config.SEED,
        )

    def fit(self, X, y):
        best = np.inf
        for depth in self.depths:
            curve = np.zeros(self.N_MAX)
            for a, b in self.cv:
                g = self._make(self.N_MAX, depth).fit(X[a], y[a])
                curve += [float(((y[b] - p) ** 2).sum()) for p in g.staged_predict(X[b])]
            k = int(curve.argmin())
            if curve[k] < best:
                best, self.best_params_ = curve[k], {"n": k + 1, "depth": depth}
        self.model_ = self._make(**self.best_params_).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class BaggedRidge(BaseEstimator, RegressorMixin):
    """선수 80%와 피처 50%를 무작위로 뽑아 학습한 Ridge 200개의 평균 (random patches, Lec7 p23)."""

    def fit(self, X, y, sample_weight=None):
        alpha = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X, y, sample_weight=sample_weight).alpha_
        self.model_ = BaggingRegressor(Ridge(alpha=alpha), n_estimators=200, max_samples=0.8, max_features=0.5, random_state=config.SEED)
        self.model_.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class RBFSimilarity(BaseEstimator, TransformerMixin):
    """기준점(K-means 중심)마다 가우시안 유사도를 새 특징으로 만든다 (Lec2 p49, Lec5 p18–20)."""

    def __init__(self, k=10, gamma=0.01):
        self.k, self.gamma = k, gamma

    def fit(self, X, y=None):
        self.centers_ = KMeans(self.k, n_init=5, random_state=config.SEED).fit(X).cluster_centers_
        return self

    def transform(self, X):
        return rbf_kernel(X, self.centers_, gamma=self.gamma)


class RidgeThenBoost(BaseEstimator, RegressorMixin):
    """Ridge가 남긴 잔차를 얕은 부스팅으로 이어 학습한다 (Lec7 p39–46).

    직선이 설명할 몫을 먼저 빼므로, Ridge보다 좋아진 만큼이 곧 나무가 새로 찾은 비선형 신호다.
    안쪽 CV에서 나무 0그루(= Ridge만)가 가장 좋으면 부스팅을 쓰지 않는다.
    """

    N_MAX = 150

    def __init__(self, cv=None):
        self.cv = cv

    def _boost(self, n, depth):
        return GradientBoostingRegressor(
            n_estimators=n, max_depth=depth, learning_rate=0.03, subsample=0.7, max_features=0.5, min_samples_leaf=10, random_state=config.SEED)

    def fit(self, X, y):
        self.ridge_ = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X, y)
        best, self.boost_, self.best_params_ = np.inf, None, {"n": 0, "depth": 0}
        for depth in (1, 2, 3):
            curve = np.zeros(self.N_MAX + 1)
            for a, b in self.cv:
                lin = Ridge(alpha=self.ridge_.alpha_).fit(X[a], y[a])
                r_a, r_b = y[a] - lin.predict(X[a]), y[b] - lin.predict(X[b])
                curve += [float((r_b**2).sum())] + [float(((r_b - p) ** 2).sum()) for p in self._boost(self.N_MAX, depth).fit(X[a], r_a).staged_predict(X[b])]
            k = int(curve.argmin())
            if curve[k] < best:
                best, self.best_params_ = curve[k], {"n": k, "depth": depth if k else 0}
        if self.best_params_["n"]:
            self.boost_ = self._boost(**self.best_params_).fit(X, y - self.ridge_.predict(X))
        return self

    def predict(self, X):
        return self.ridge_.predict(X) + (self.boost_.predict(X) if self.boost_ is not None else 0.0)


def _multi_forest() -> RandomForestRegressor:
    """타깃 5개를 한 나무로 함께 예측하는 랜덤포레스트 (Lec3 p43 다중출력 + Lec7 p26). 설정은 튜닝하지 않고 고정했다."""
    return RandomForestRegressor(n_estimators=300, max_features=0.3, min_samples_leaf=5, random_state=config.SEED, n_jobs=1)


def make_model(kind: str, inner_cv: list):
    """모델 이름 → 학습 폴드 안에서 하이퍼파라미터를 고르는 추정기. 격자는 표본 크기에 맞춰 작게 고정했다."""
    if kind == "linear":
        return LinearRegression()
    if kind == "ridge":
        return RidgeCV(alphas=np.logspace(-2, 4, 25))
    if kind == "lasso":
        return LassoCV(n_alphas=40, cv=inner_cv, max_iter=5000)
    if kind == "enet":
        return ElasticNetCV(l1_ratio=[0.2, 0.5, 0.9], n_alphas=40, cv=inner_cv, max_iter=5000)
    if kind == "poly":
        return make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), RidgeCV(alphas=np.logspace(0, 6, 25)))
    if kind == "rf":
        return OOBForest()
    if kind == "gb":
        return BoostCV(cv=inner_cv)
    if kind in ("gb1", "gb2", "gb3"):  # 깊이 1 = 특징을 하나씩 더하기만 함, 2–3 = 특징끼리의 상호작용까지 (Lec7 p40–46)
        return BoostCV(cv=inner_cv, depths=(int(kind[-1]),))
    if kind == "ridgegb":
        return RidgeThenBoost(cv=inner_cv)
    if kind == "svrwide":  # 넓은 범위를 무작위로 탐색 (Lec2 p62)
        return RandomizedSearchCV(SVR(kernel="rbf"), {"C": loguniform(0.03, 30), "gamma": loguniform(1e-4, 0.1), "epsilon": uniform(0.01, 0.4)},
                                  n_iter=40, cv=inner_cv, scoring="neg_mean_squared_error", random_state=config.SEED, n_jobs=1)
    if kind == "bag":
        return BaggedRidge()
    if kind == "pcarf":  # 축을 돌린 뒤 트리 (Lec6 p29)
        return make_pipeline(StandardScaler(), PCA(0.95, random_state=config.SEED), OOBForest())
    est, grid = {
        # 전처리도 하이퍼파라미터처럼 격자 탐색 (Lec8 p14·p33, Lec9 p29)
        "pca": (Pipeline([("s", StandardScaler()), ("pca", PCA(random_state=config.SEED)), ("reg", Ridge())]),
                {"pca__n_components": [3, 6, 10, 20], "reg__alpha": [1, 10, 100]}),
        "kpca": (Pipeline([("s", StandardScaler()), ("pca", KernelPCA(kernel="rbf", random_state=config.SEED)), ("reg", Ridge())]),
                 {"pca__n_components": [5, 15], "pca__gamma": [0.001, 0.003, 0.01], "reg__alpha": [0.01, 0.1, 1]}),
        "kmeans": (Pipeline([
            ("s", StandardScaler()), ("u", FeatureUnion([("x", FunctionTransformer()), ("km", KMeans(n_init=5, random_state=config.SEED))])),
            ("s2", StandardScaler()), ("reg", Ridge())]), {"u__km__n_clusters": [5, 10, 20], "reg__alpha": [3, 10, 30, 100]}),
        "rbfsim": (Pipeline([
            ("s", StandardScaler()), ("u", FeatureUnion([("x", FunctionTransformer()), ("sim", RBFSimilarity())])),
            ("s2", StandardScaler()), ("reg", Ridge())]), {"u__sim__k": [5, 15], "u__sim__gamma": [0.003, 0.01, 0.03], "reg__alpha": [10, 30, 100, 300]}),
        "bins": (Pipeline([("bin", KBinsDiscretizer(encode="onehot-dense", strategy="quantile", subsample=None)), ("reg", Ridge())]),
                 {"bin__n_bins": [3, 5], "reg__alpha": [10, 30, 100, 300]}),
        "knn": (Pipeline([("s", StandardScaler()), ("reg", KNeighborsRegressor())]),
                {"reg__n_neighbors": [10, 20, 40], "reg__weights": ["uniform", "distance"]}),
        "svrlin": (SVR(kernel="linear", max_iter=200_000), {"C": [0.003, 0.01, 0.03, 0.1], "epsilon": [0.05, 0.2]}),
        # 다항 커널 (Lec5 p16–17): 열을 늘리지 않고 2·3차 관계를 본다. coef0=1로 낮은 차수 항도 함께 쓴다
        "svrpoly": (SVR(kernel="poly", coef0=1.0, gamma="scale", max_iter=200_000), {"C": [0.003, 0.03, 0.3], "degree": [2, 3], "epsilon": [0.05, 0.2]}),
        "svr": (SVR(kernel="rbf"), {"C": [0.3, 1, 3], "gamma": [0.003, 0.01, 0.03], "epsilon": [0.05, 0.2]}),
        "tree": (DecisionTreeRegressor(random_state=config.SEED), {"max_depth": [2, 3, 5], "min_samples_leaf": [5, 10, 20]}),
    }[kind]
    return GridSearchCV(est, grid, cv=inner_cv, scoring="neg_mean_squared_error", n_jobs=1)


def _tuned_clone(est):
    """학습이 끝난 추정기에서 고른 하이퍼파라미터만 남긴 새 모델 (Stacking의 안쪽 예측용)."""
    if isinstance(est, RidgeCV):
        return Ridge(alpha=est.alpha_)
    if isinstance(est, OOBForest):
        return RandomForestRegressor(n_estimators=200, random_state=config.SEED, **est.best_params_)
    return clone(est.best_estimator_)


# =====================================================================
# [단계: 데이터] Train 평가 표본과 폴드
# =====================================================================
def load_stage6_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train 선수(408명)와 컴바인 트라이얼 표를 불러온다. Test는 반환하지 않는다."""
    master = pd.read_parquet(config.PROCESSED_FILES["master_player_table"])
    train_df, _ = create_or_load_test_split(master, overwrite=False)
    trials = pd.read_parquet(config.PROCESSED_FILES["combine_trials"])
    return train_df, trials


def eval_sample(train_df: pd.DataFrame, target: str = PRIMARY_TARGET, min_plays: int | None = None) -> pd.DataFrame:
    """타깃이 있고 노출이 충분한 선수만 남긴다. 기본값은 Stage 3의 저노출 기준(20플레이)이다."""
    base = relative_label_base(target) or target
    d = train_df[train_df[base].notna() & ~train_df["low_exposure"]]
    if min_plays is not None:
        d = d[d["g_n_plays"] >= min_plays]
    return d.reset_index(drop=True)


def preseason_rows(train_df: pd.DataFrame) -> pd.DataFrame:
    """정규시즌 노출이 20플레이 미만이라 평가에서 빠진 Train 선수 중 프리시즌까지 합치면 기록이 있는 선수. 학습에만 쓴다.

    학습곡선(Lec4 p40–44)에서 검증 점수가 아직 오르는 중이었으므로 학습 인원을 늘리는 방법이다. 타깃은 프리시즌 포함 값으로 바꾼다
    (두 정의를 모두 가진 선수에서 상관 0.99 / 0.96). 기록이 적은 만큼 학습 가중치 n / (n + 20)으로 낮춰 쓴다.
    """
    pre = [f"{t}_with_pre" for t in TARGETS]
    d = train_df[train_df["low_exposure"] & train_df[pre].notna().all(axis=1)].copy()
    d[list(TARGETS)] = d[pre].to_numpy(float)
    d["g_n_plays"] = d["g_n_plays_with_pre"]
    return d.reset_index(drop=True)


def make_folds(sub: pd.DataFrame, seed: int = config.SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stage 4 `evaluate_pipeline_cv`와 똑같은 25개 폴드 (seed를 바꾸면 다른 분할)."""
    cv = RepeatedStratifiedKFold(n_splits=config.CV_N_SPLITS, n_repeats=config.CV_N_REPEATS, random_state=seed)
    return list(cv.split(sub, sub["combine_position"]))


def _inner_cv(tr: pd.DataFrame) -> list:
    """하이퍼파라미터 선택용 안쪽 5-fold (포지션 층화)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    return list(cv.split(np.zeros(len(tr)), tr["combine_position"]))


def _target_values(tr: pd.DataFrame, frames: list[pd.DataFrame], target: str) -> list[np.ndarray]:
    """원본 타깃은 그대로, 코호트 상대 타깃은 학습 폴드로만 기준을 잡아 만든다."""
    if relative_label_base(target) is None:
        return [f[target].to_numpy(float) for f in frames]
    enc = RelativeTargetEncoder().fit(tr)
    return [enc.transform(f)[target].to_numpy(float) for f in frames]


def _group_mean(tr: pd.DataFrame, y: np.ndarray, frames: list[pd.DataFrame], group: str | None, weight: np.ndarray | None = None) -> list[np.ndarray]:
    """학습 폴드의 그룹별 (가중) 타깃 평균을 각 frame에 붙인다. 학습 폴드에 없는 그룹은 포지션 평균으로 대신한다."""
    if group is None:
        return [np.zeros(len(f)) for f in frames]
    w = np.ones(len(y)) if weight is None else weight
    d = pd.DataFrame({"wy": y * w, "w": w})

    def mean(col):
        g = d.groupby(tr[col].to_numpy()).sum()
        return g["wy"] / g["w"]

    mu, mu_pos = mean(group), mean("combine_position")
    return [f[group].map(mu).fillna(f["combine_position"].map(mu_pos)).to_numpy(float) for f in frames]


# =====================================================================
# [단계: 학습·예측] 폴드 하나에서 (피처 세트 × 모델) 예측 만들기
# =====================================================================
def _fit_predict(
    tr: pd.DataFrame, va: pd.DataFrame, y: np.ndarray, trials: pd.DataFrame,
    specs: list[tuple[str, str]], sample_weight: np.ndarray | None = None,
    extra: pd.DataFrame | None = None, target: str | None = None,
) -> dict[str, np.ndarray]:
    """학습 폴드로만 [전처리 → (선택) 그룹 평균 제거 → 모델]을 학습하고 검증 폴드를 예측한다.

    이름이 `*`로 끝나는 모델은 학습 폴드에 extra(프리시즌 선수)를 더하고 노출 가중치를 줘서 학습한다.
    """
    starred = [s for s in specs if s[1].endswith("*")]
    if starred:
        both = pd.concat([tr, extra], ignore_index=True)
        n = both["g_n_plays"].to_numpy(float)
        more = _fit_predict(both, va, np.r_[y, extra[target].to_numpy(float)], trials, [(fs, m[:-1]) for fs, m in starred],
                            sample_weight=n / (n + config.EXPOSURE_WEIGHT_K), target=target)
        more = {f"{k}*": v for k, v in more.items()}
        plain = [s for s in specs if s not in starred]
        rest = _fit_predict(tr, va, y, trials, plain, sample_weight, target=target) if plain else {}
        return {_spec_name(s): {**more, **rest}[_spec_name(s)] for s in specs}

    inner = _inner_cv(tr)
    base = {c: _group_mean(tr, y, [tr, va], g, sample_weight) for c, g in CENTER_GROUP.items()}
    matrices, fitted = {}, {}

    def matrix(fs, kind, suffix, imputer):
        how = {None: "none" if kind in NATIVE_NAN else "group_median", "median": "group_median"}.get(imputer, imputer)
        if (fs, how, suffix) not in matrices:
            pipe = build_matrix_pipeline(fs, trials, how, center=CENTER_GROUP[suffix])
            matrices[(fs, how, suffix)] = (pipe.fit_transform(tr), pipe.transform(va))
        return matrices[(fs, how, suffix)]

    def fit(fs, model):
        if (fs, model) not in fitted:
            kind, suffix, imputer = _split_name(model)
            X_tr, X_va = matrix(fs, kind, suffix, imputer)
            if kind == "multirf":
                fitted[(fs, model)] = fit_multi(X_tr, X_va, CENTER_GROUP[suffix])
                return fitted[(fs, model)]
            kw = {} if sample_weight is None else {"sample_weight": sample_weight}
            est = make_model(kind, inner).fit(X_tr, y - base[suffix][0], **kw)
            fitted[(fs, model)] = (est, np.ravel(est.predict(X_va)) + base[suffix][1])
        return fitted[(fs, model)]

    def fit_multi(X_tr, X_va, group):
        """타깃 5개를 그룹 평균을 빼고 표준화해 한꺼번에 학습하고, 필요한 타깃의 예측만 원래 단위로 돌려준다."""
        Y = tr[list(TARGETS)].to_numpy(float)
        means = [_group_mean(tr, Y[:, j], [tr, va], group, sample_weight) for j in range(Y.shape[1])]
        R = Y - np.column_stack([m[0] for m in means])
        sd = np.sqrt(np.average(R**2, axis=0, weights=sample_weight))
        j = list(TARGETS).index(target)
        est = _multi_forest().fit(X_tr, R / sd, sample_weight=sample_weight)
        return est, est.predict(X_va)[:, j] * sd[j] + means[j][1]

    def stack(fs):
        """Ridge·RF·SVR의 안쪽 폴드 밖 예측을 Ridge로 섞는다. 블렌더도 포지션 평균을 뺀 값으로 학습한다."""
        z_tr, z_va = np.empty((len(tr), len(STACK_MEMBERS))), np.empty((len(va), len(STACK_MEMBERS)))
        for j, m in enumerate(STACK_MEMBERS):
            est, z_va[:, j] = fit(fs, m)
            kind, suffix, _ = _split_name(m)
            X_tr = matrix(fs, kind, suffix, None)[0]
            for a, b in inner:
                mu_a, mu_b = _group_mean(tr.iloc[a], y[a], [tr.iloc[a], tr.iloc[b]], CENTER_GROUP[suffix])
                z_tr[b, j] = np.ravel(_tuned_clone(est).fit(X_tr[a], y[a] - mu_a).predict(X_tr[b])) + mu_b
        mu_tr, mu_va = base["+c"]
        blend = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(z_tr - mu_tr[:, None], y - mu_tr)
        return blend.predict(z_va - mu_va[:, None]) + mu_va

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fs, model in specs:
            if fs in MEAN_MODELS:
                out[fs] = _group_mean(tr, y, [va], MEAN_MODELS[fs])[0]
            elif model == "vote":
                out[f"{fs} | {model}"] = np.mean([fit(*m)[1] for m in VOTE_MEMBERS], axis=0)
            else:
                out[f"{fs} | {model}"] = stack(fs) if model == "stack" else fit(fs, model)[1]
    return out


def _fit_predict_by_position(tr, va, y, trials, specs, sample_weight=None, extra=None, target=None) -> dict[str, np.ndarray]:
    """포지션마다 모델을 따로 학습해 자기 포지션만 예측한다."""
    out = {_spec_name(s): np.empty(len(va)) for s in specs}
    for pos in va["combine_position"].unique():
        a, b = (tr["combine_position"] == pos).to_numpy(), (va["combine_position"] == pos).to_numpy()
        for k, p in _fit_predict(tr[a], va[b], y[a], trials, specs).items():
            out[k][b] = p
    return out


def run_cv(
    sub: pd.DataFrame, trials: pd.DataFrame, specs: list[tuple[str, str]], target: str = PRIMARY_TARGET,
    folds: list | None = None, weighted: bool = False, per_position: bool = False, n_jobs: int = -1, extra: pd.DataFrame | None = None,
) -> dict[str, dict]:
    """specs = [(피처 세트, 모델), ...]를 같은 폴드로 평가해 폴드별 점수와 폴드 밖(OOF) 예측을 반환한다.

    extra는 `*` 모델의 학습에만 더해지며 평가 선수(sub)와 겹치지 않는다.
    """
    assert extra is None or not set(extra["nfl_id"]) & set(sub["nfl_id"]), "extra가 평가 선수와 겹침"
    folds = folds if folds is not None else make_folds(sub)
    predict = _fit_predict_by_position if per_position else _fit_predict

    def one(tr_idx, va_idx):
        tr, va = sub.iloc[tr_idx], sub.iloc[va_idx]
        y_tr, y_va = _target_values(tr, [tr, va], target)
        w = tr["exposure_weight"].to_numpy(float) if weighted else None
        return y_va, predict(tr, va, y_tr, trials, specs, w, extra=extra, target=target)

    parts = Parallel(n_jobs=n_jobs)(delayed(one)(a, b) for a, b in folds)
    pos, subpos = sub["combine_position"].to_numpy(), sub["sub_position"].to_numpy()
    res = {}
    for name in parts[0][1]:
        rec = {k: [] for k in ("r2_within_pos_folds", "r2_within_sub_folds", "r2_overall_folds", "rmse_folds", "mae_folds", "oof")}
        for (_, va_idx), (y_va, pred) in zip(folds, parts):
            p = pred[name]
            rec["r2_within_pos_folds"].append(_within_group_r2(y_va, p, pos[va_idx]))
            rec["r2_within_sub_folds"].append(_within_group_r2(y_va, p, subpos[va_idx]))
            rec["r2_overall_folds"].append(r2_score(y_va, p))
            rec["rmse_folds"].append(float(np.sqrt(np.mean((y_va - p) ** 2))))
            rec["mae_folds"].append(mean_absolute_error(y_va, p))
            rec["oof"].append(pd.DataFrame({"idx": va_idx, "y": y_va, "pred": p}))
        res[name] = {k: (np.asarray(v) if k != "oof" else v) for k, v in rec.items()}
    return res


# =====================================================================
# [단계: 비교 판정] 짝지은 차이 표
# =====================================================================
def _delta_columns(res: dict[str, dict], baseline: str, metric: str) -> dict[str, dict]:
    """기준 대비 차이 통계. p_value는 보정 t검정(자유도 24), 여러 번 비교할 때 q값 계산에 쓴다."""
    out = {}
    for name, c in _paired_vs_baseline(res, baseline, metric).items():
        row = {k: v for k, v in c.items() if k != "delta_std"}
        se = c["delta_se_corrected"]
        row["p_value"] = round(float(2 * stats.t.sf(abs(c["delta_mean"]) / se, len(res[name][metric]) - 1)), 4) if se > 0 else np.nan
        out[name] = row
    return out


def _bh_q(p: pd.Series) -> pd.Series:
    """Benjamini–Hochberg q값 (NaN은 그대로 둔다)."""
    out, ok = pd.Series(np.nan, index=p.index), p.dropna().sort_values()
    if len(ok):
        q = ok.to_numpy() * len(ok) / np.arange(1, len(ok) + 1)
        out[ok.index] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1.0).round(4)
    return out


def summarize(res: dict[str, dict], baseline: str | None = BASELINE, metric: str = "r2_within_pos_folds", **extra) -> pd.DataFrame:
    """평균 점수(RMSE·MAE·R² 3종) + 기준 모델과의 짝지은 비교(`metric` 기준 보정 SE, 승수, 판정) 표."""
    paired = _delta_columns(res, baseline, metric) if baseline in res else {}
    rows = []
    for name, r in res.items():
        fs, _, model = name.partition(" | ")
        mean = {k: round(float(r[f"{k}_folds"].mean()), 4) for k in ("rmse", "mae", "r2_overall", "r2_within_pos", "r2_within_sub")}
        rows.append({**extra, "feature_set": fs, "model": model or "-", **mean,
                     "r2_within_pos_std": round(float(r["r2_within_pos_folds"].std()), 4), **paired.get(name, {})})
    return pd.DataFrame(rows)


def paired_steps(res: dict[str, dict], pairs: dict[str, tuple[str, str]], models: list[str], metric: str, **extra) -> pd.DataFrame:
    """같은 모델에서 피처 세트만 바꿨을 때(앞 → 뒤)의 증분 표."""
    rows = []
    for label, (a, b) in pairs.items():
        for m in models:
            ka, kb = f"{a} | {m}", f"{b} | {m}"
            if ka in res and kb in res:
                rows.append({
                    **extra, "step": label, "from_set": a, "to_set": b, "model": m, "metric": metric.replace("_folds", ""),
                    "score_from": round(float(res[ka][metric].mean()), 4), "score_to": round(float(res[kb][metric].mean()), 4),
                    **_delta_columns({ka: res[ka], kb: res[kb]}, ka, metric)[kb],
                })
    return pd.DataFrame(rows)


def choose_final(tab: pd.DataFrame) -> str:
    """미리 정한 규칙: 기준 모델보다 '우위'인 후보가 있으면 그중 최고, 없으면 기준 모델."""
    win = tab[tab["verdict"] == "우위"]
    if win.empty:
        return BASELINE
    best = win.loc[win["r2_within_pos"].idxmax()]
    return f"{best['feature_set']} | {best['model']}"


# =====================================================================
# [단계: 타깃 신뢰도] 이 타깃을 이론적으로 얼마까지 맞힐 수 있는가
# =====================================================================
def target_reliability(train_df: pd.DataFrame, n_rep: int = 20) -> pd.DataFrame:
    """선수별 플레이를 둘로 나눠 타깃을 두 번 계산하고 그룹 내 상관으로 신뢰도를 잰다 (Spearman–Brown 보정).

    신뢰도는 그룹 내부 R²의 대략적인 상한이다. 경기 단위로 나누면 경기마다 달라지는 상황(상대·날씨·역할)까지
    잡음으로 세므로 더 엄격하고, 플레이 단위로 나누면 더 관대하다.
    """
    def p99(x):
        return float(np.nanpercentile(x.dropna(), 99))

    spec = {
        "g_smax_top5pct_mean": ("s_max", _top_percent_mean), "g_amax_p99": ("a_max", p99),
        "g_accel_tan_p99": ("a_tan_pos_max", p99), "g_decel_tan_p99": ("a_tan_neg_max", p99),
        "g_centripetal_p99": ("a_lat_max", p99),
    }
    e = eval_sample(train_df).set_index("nfl_id")
    peaks = pd.read_parquet(config.PROCESSED_FILES["game_play_peaks"])
    d = peaks[peaks["season_type"].isin(config.TARGET_SEASON_TYPES) & peaks["nfl_id"].isin(e.index)]
    games = d[["nfl_id", "game_id"]].drop_duplicates()

    def within(x, g="combine_position"):
        return x - x.groupby(e[g].reindex(x.index)).transform("mean")

    rng = np.random.default_rng(config.SEED)
    acc = {(t, h): [] for t in spec for h in ("game", "play", "game_sub")}
    for _ in range(n_rep):
        g = games.assign(u=rng.random(len(games)))
        g["half"] = g.groupby("nfl_id")["u"].rank(method="first").astype(int) % 2
        halves = {
            "game": d.merge(g[["nfl_id", "game_id", "half"]], on=["nfl_id", "game_id"], how="left")["half"].to_numpy(),
            "play": rng.integers(0, 2, len(d)),
        }
        for how, h in halves.items():
            for t, (col, fn) in spec.items():
                z = pd.concat([d[h == k].groupby("nfl_id")[col].apply(fn) for k in (0, 1)], axis=1, keys=[0, 1]).dropna()
                groups = [(how, "combine_position")] + ([("game_sub", "sub_position")] if how == "game" else [])
                for key, g_col in groups:
                    r = float(np.corrcoef(within(z[0], g_col), within(z[1], g_col))[0, 1])
                    acc[(t, key)].append(2 * r / (1 + r))
    return pd.DataFrame([{
        "target": t, "target_ko": TARGETS[t], "n": int(e[t].notna().sum()),
        "reliability_game_split": round(float(np.mean(acc[(t, "game")])), 3),
        "reliability_play_split": round(float(np.mean(acc[(t, "play")])), 3),
        "reliability_game_split_within_sub": round(float(np.mean(acc[(t, "game_sub")])), 3),
        "r_within_log_plays": round(float(within(e[t]).corr(within(np.log(e["g_n_plays"])))), 3),
        "r_within_forty": round(float(within(e[t]).corr(within(e["forty"]))), 3),
    } for t in spec])


# =====================================================================
# [단계: 실험 A] 기준선 3개 + 모델 사다리 × 특징 집합 × 타깃 2개
# =====================================================================
def exp_ladder(train_df, trials) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """사다리 전체 표, 피처 세트를 바꿨을 때의 증분 표, 폴드 결과를 반환한다."""
    specs = [("position_mean", "-"), ("sub_position_mean", "-"), ("Forty", "linear"), ("FS-Forty", "ridge+c"), ("FS-Body", "ridge+c"), ("FS-Trad", "ridge")]
    specs += [(fs, m) for fs in PLAN_SETS + STAGE4_SETS for m in LADDER] + [("FS-Trad", "poly+c")]
    steps = {"A → C (트래킹 추가)": ("FS-Trad", "FS-Combo"), "A → B (트래킹으로 교체)": ("FS-Trad", "FS-Track"), "C → D (NGS 추가)": ("FS-Combo", "FS-Combo+NGS"),
             "A → Core (나이·학교·핵심 트래킹)": ("FS-Trad", "FS-Core"), "A → Phys (나이·물리 지수)": ("FS-Trad", "FS-Phys"), "Phys → Biomech (트래킹 추가)": ("FS-Phys", "FS-Biomech")}
    tabs, incs, results = [], [], {}
    for t in MAIN_TARGETS:
        sub = eval_sample(train_df, t)
        res = run_cv(sub, trials, specs, target=t)
        results[t] = res
        tabs.append(summarize(res, target=t, n=len(sub)))
        incs.append(paired_steps(res, steps, LADDER, "r2_within_pos_folds", target=t))
    return pd.concat(tabs, ignore_index=True), pd.concat(incs, ignore_index=True), results


# =====================================================================
# [단계: 실험 B] 전통 피처에 블록 하나씩
# =====================================================================
def exp_blocks(train_df, trials) -> pd.DataFrame:
    """FS-Trad + Ridge에 하위 포지션·나이·스킬 드릴·F-V·드릴별 Z·아키타입을 하나씩 더한다."""
    tabs = []
    for t in MAIN_TARGETS:
        sub = eval_sample(train_df, t)
        tabs.append(summarize(run_cv(sub, trials, [(fs, "ridge+c") for fs in ["FS-Trad"] + BLOCK_SETS], target=t), baseline="FS-Trad | ridge+c", target=t))
    return pd.concat(tabs, ignore_index=True)


# =====================================================================
# [단계: 실험 C] Q2 — 트래킹의 순수 증분
# =====================================================================
def exp_tracking(train_df, trials) -> tuple[pd.DataFrame, dict]:
    """같은 포지션 안에서 트래킹을 더했을 때의 증분. 타깃 5종 × 짝 3종 × 모델 3종.

    짝을 이루는 두 세트의 차이는 트래킹 피처뿐이다. q_value는 45번 비교에 대한 보정값이다.
    """
    specs = [(fs, m) for pair in TRACKING_PAIRS.values() for fs in pair for m in TRACKING_MODELS]
    extra, tabs, results = preseason_rows(train_df), [], {}
    for t in TARGETS:
        sub = eval_sample(train_df, t)
        res = run_cv(sub, trials, specs, target=t, extra=extra)
        results[t] = res
        tabs.append(paired_steps(res, TRACKING_PAIRS, TRACKING_MODELS, "r2_within_pos_folds", target=t, target_ko=TARGETS[t]))
    tab = pd.concat(tabs, ignore_index=True)
    tab["q_value"] = _bh_q(tab["p_value"])
    return tab, results


# =====================================================================
# [단계: 실험 D] 하위 포지션 점검 — 이 예측력은 무엇을 맞힌 것인가
# =====================================================================
def exp_subposition(train_df, trials) -> pd.DataFrame:
    """하위 포지션 평균만 아는 모델을 기준으로, 컴바인 정보가 하위 포지션 안에서 더하는 예측력을 잰다."""
    specs = [("sub_position_mean", "-"), ("FS-Forty", "ridge+s"), ("FS-Body", "ridge+s"), ("FS-Trad", "ridge+s"), ("FS-Trad", "rf+s")]
    tabs = []
    for t in TARGETS:
        sub = eval_sample(train_df, t)
        res = run_cv(sub, trials, specs, target=t)
        tabs.append(summarize(res, baseline="sub_position_mean", metric="r2_within_sub_folds", target=t, target_ko=TARGETS[t]))
    return pd.concat(tabs, ignore_index=True)


# =====================================================================
# [단계: 실험 E] 포지션별 모델 vs 통합 모델
# =====================================================================
PER_POSITION_SPECS = [("Forty", "linear"), ("FS-Trad", "ridge+c"), ("FS-Trad", "rf+c"), ("Biomech-sel", "rf+c")]


def exp_per_position(train_df, trials) -> tuple[pd.DataFrame, pd.DataFrame]:
    """포지션마다 따로 학습한 모델과 통합 모델을 같은 폴드에서 비교한다. TE는 20명이라 참고용이다."""
    rows, pos_rows = [], []
    for t in MAIN_TARGETS:
        sub = eval_sample(train_df, t)
        pooled = run_cv(sub, trials, PER_POSITION_SPECS, target=t)
        split = run_cv(sub, trials, PER_POSITION_SPECS, target=t, per_position=True)
        for name in pooled:
            pair = {"통합": pooled[name], "포지션별": split[name]}
            for how, r in pair.items():
                rows.append({
                    "target": t, "spec": name, "training": how,
                    "rmse": round(float(r["rmse_folds"].mean()), 4),
                    "r2_within_pos": round(float(r["r2_within_pos_folds"].mean()), 4),
                    "r2_within_sub": round(float(r["r2_within_sub_folds"].mean()), 4),
                    **_delta_columns(pair, "통합", "r2_within_pos_folds")[how],
                })
                pos_rows.append(by_position({f"{name} ({how})": r}, sub).assign(target=t))
    return pd.DataFrame(rows), pd.concat(pos_rows, ignore_index=True)


# =====================================================================
# [단계: 실험 F] 결측 처리 3종 — 최종 후보에서만
# =====================================================================
def exp_imputers(train_df, trials, candidates: list[str]) -> pd.DataFrame:
    """포지션 중앙값(기준) vs KNN vs MICE. 전체 조합이 아니라 후보 모델에서만 확인한다."""
    sub, tabs = eval_sample(train_df), []
    for name in candidates:
        fs, m = name.split(" | ")
        res = run_cv(sub, trials, [(fs, f"{m}@{imp}") for imp in ("median", "knn", "mice")])
        tabs.append(summarize(res, baseline=f"{name}@median", candidate=name))
    return pd.concat(tabs, ignore_index=True)


# =====================================================================
# [단계: 실험 G] 민감도 — 노출 기준 · 프리시즌 · 가중 학습 · 시즌 밖 예측 · 다른 타깃
# =====================================================================
def exp_sensitivity(train_df, trials) -> pd.DataFrame:
    """설정을 바꿔도 결론이 유지되는지 본다. 연도별 예측은 폴드가 하나라 판정하지 않는다."""
    specs = [("sub_position_mean", "-"), ("Forty", "linear"), ("FS-Trad", "ridge"), ("FS-Trad", "ridge+c"), ("Phys-sel", "rf+c"), ("Biomech-sel", "rf+c")]
    tabs = []

    def add(scenario, target, sub, **kw):
        res = run_cv(sub, trials, specs, target=target, **kw)
        base, n = (None, len(kw["folds"][0][1])) if "folds" in kw else (BASELINE, len(sub))
        tabs.append(summarize(res, baseline=base, scenario=scenario, target=target, n=n))

    for t, cuts in ((PRIMARY_TARGET, (50, 100, 200)), (SECONDARY_TARGET, (100,))):
        for n_min in cuts:
            add(f"노출 ≥ {n_min}", t, eval_sample(train_df, t, min_plays=n_min))
        add("프리시즌 포함 타깃", f"{t}_with_pre", eval_sample(train_df, f"{t}_with_pre"))
    sub = eval_sample(train_df)
    add("노출 가중 학습", PRIMARY_TARGET, sub, weighted=True)
    add("코호트 상대 타깃", f"{PRIMARY_TARGET}_cohort_z", eval_sample(train_df, f"{PRIMARY_TARGET}_cohort_z"))
    for year in sorted(sub["draft_year"].unique()):
        hold = (sub["draft_year"] == year).to_numpy()
        add(f"{year} 클래스 예측", PRIMARY_TARGET, sub, folds=[(np.where(~hold)[0], np.where(hold)[0])])
    return pd.concat(tabs, ignore_index=True)


# =====================================================================
# [단계: 실험 H] 강의 기법으로 개선 — 무엇이 실제로 도움이 되는가
# =====================================================================
IMPROVEMENTS = [  # (설명, 강의 근거, 특징 집합, 모델)
    ("기준 모델", "Lec4 Ridge", "FS-Trad", "ridge"),
    ("포지션 차이를 X·y에서 뺌", "Lec5 p12 중심화", "FS-Trad", "ridge+c"),
    ("중심화 + 프리시즌 선수", "위 + Lec4 p40–44 학습곡선", "FS-Trad", "ridge+c*"),
    ("중심화 + 트래킹까지", "위 + FS-C", "FS-Combo", "ridge+c*"),
    ("다중출력 RF", "Lec3 p43, Lec7 p26", "FS-Trad", "multirf+c"),
    ("다중출력 RF", "Lec3 p43, Lec7 p26", "FS-Combo", "multirf+c"),
    ("다중출력 RF", "Lec3 p43, Lec7 p26", "FS-Biomech", "multirf+c"),
    ("다중출력 RF + 프리시즌", "위 + Lec4", "FS-Combo", "multirf+c*"),
    ("두 모델 평균", "Lec7 p8", VOTE_SET, "vote"),
    ("두 모델 평균 + 프리시즌 (최종)", "Lec7 p8 + Lec4", VOTE_SET, "vote*"),
    ("배깅 Ridge (random patches)", "Lec7 p14–23", "FS-Trad", "bag+c"),
    ("배깅 Ridge (random patches)", "Lec7 p14–23", "FS-Combo", "bag+c"),
    ("PCA + Ridge", "Lec8 p14", "FS-Combo", "pca+c"),
    ("커널 PCA + Ridge", "Lec8 p33–35", "FS-Combo", "kpca+c"),
    ("K-means 거리 특징 + Ridge", "Lec9 p29–31", "FS-Trad", "kmeans+c"),
    ("PCA로 축을 돌린 뒤 RF", "Lec6 p29", "FS-Combo", "pcarf+c"),
]


NONLINEAR_SETS = ["FS-Mini", "FS-Trad", "FS-Combo"]
NONLINEAR = [  # (모델, 설명, 강의 근거, 그림 라벨)
    ("ridge+c", "직선 (비교 기준)", "Lec4 Ridge", "Ridge (straight lines)"),
    ("poly+c", "2차 다항 특징 + Ridge", "Lec4 다항 회귀", "Degree-2 features + Ridge"),
    ("bins+c", "구간 나누기 + Ridge", "Lec2 p48", "Quantile bins + Ridge"),
    ("rbfsim+c", "RBF 유사도 특징 + Ridge", "Lec2 p49, Lec5 p18–20", "RBF similarity + Ridge"),
    ("svr+c", "SVR (RBF)", "Lec5 p18–22", "SVR, RBF kernel"),
    ("svrwide+c", "SVR (RBF), 넓은 무작위 탐색", "Lec2 p62", "SVR, RBF, random search"),
    ("svrpoly+c", "SVR (다항 커널)", "Lec5 p16–17", "SVR, polynomial kernel"),
    ("knn+c", "k-최근접 이웃", "Lec1 p22", "k-nearest neighbors"),
    ("rf+c", "랜덤포레스트", "Lec7 p26–27", "Random Forest"),
    ("gb1+c", "부스팅, 깊이 1 (상호작용 없음)", "Lec7 p40–46", "Boosting, depth 1"),
    ("gb2+c", "부스팅, 깊이 2", "Lec7 p40–46", "Boosting, depth 2"),
    ("gb3+c", "부스팅, 깊이 3", "Lec7 p40–46", "Boosting, depth 3"),
    ("ridgegb+c", "Ridge + 잔차 부스팅", "Lec7 p39–41", "Ridge, then boosting on residuals"),
]


def exp_nonlinear(train_df, trials) -> pd.DataFrame:
    """비선형 회귀가 직선(Ridge)보다 나은가. 특징 수가 다른 세 집합에서 강의의 비선형 방법을 모두 같은 폴드로 잰다.

    비교 기준은 **같은 특징 집합의 Ridge**다. 그래야 특징을 고른 효과와 곡선을 쓴 효과가 섞이지 않는다.
    FS-Mini의 특징 4개는 Stage 6의 중요도를 본 뒤에 정했으므로 점수가 조금 낙관적일 수 있다.
    """
    info, tabs = pd.DataFrame(NONLINEAR, columns=["model", "what", "lecture", "label"]).drop(columns="label"), []
    for t in MAIN_TARGETS:
        sub = eval_sample(train_df, t)
        for fs in NONLINEAR_SETS:  # FS-Combo는 전처리 후 69열이라 2차 다항이면 약 2,500열이 된다. 그래서 뺀다
            specs = [(fs, m[0]) for m in NONLINEAR if not (fs == "FS-Combo" and m[0] == "poly+c")]
            tabs.append(summarize(run_cv(sub, trials, specs, target=t), baseline=f"{fs} | ridge+c", target=t))
    return pd.concat(tabs, ignore_index=True).merge(info, on="model", how="left")


def _two_way(res: dict, **extra_cols) -> pd.DataFrame:
    """기준 모델 대비(포지션 내부 R²)와 하위 포지션 평균 대비(하위 포지션 내부 R²) 비교를 한 표에 담는다."""
    a = summarize(res, **extra_cols).drop(columns=["r2_within_pos_std"])
    b = summarize(res, baseline="sub_position_mean", metric="r2_within_sub_folds")
    cols = ["delta_mean", "delta_se_corrected", "wins", "verdict"]
    return a.drop(columns="p_value").join(b[cols].rename(columns=lambda c: f"vs_submean_{c}"))


def exp_improvement(train_df, trials) -> tuple[pd.DataFrame, dict]:
    """강의에 나온 개선 방법을 같은 폴드에서 하나씩 시험한다. 도움이 안 된 것도 그대로 남긴다."""
    info = pd.DataFrame(IMPROVEMENTS, columns=["what", "lecture", "feature_set", "model"])
    extra, tabs, results = preseason_rows(train_df), [], {}
    for t in MAIN_TARGETS:
        sub = eval_sample(train_df, t)
        specs = [("sub_position_mean", "-")] + [i[2:] for i in IMPROVEMENTS]
        results[t] = run_cv(sub, trials, specs, target=t, extra=extra)
        tabs.append(_two_way(results[t], target=t))
    tab = pd.concat(tabs, ignore_index=True).merge(info, on=["feature_set", "model"], how="left")
    tab["what"] = tab["what"].fillna("하위 포지션 평균만 (컴바인 정보 없음)")
    return tab[["target", "what", "lecture"] + [c for c in tab if c not in ("target", "what", "lecture")]], results


def exp_improvement_repeats(train_df, trials, seeds=(config.SEED, 2026, 7)) -> pd.DataFrame:
    """폴드를 다르게 나눠도 개선 방향이 유지되는가. 같은 선수들이므로 폴드 운만 확인하는 검사다."""
    specs = [("sub_position_mean", "-"), ("FS-Trad", "ridge"), ("FS-Trad", "ridge+c"), ("FS-Trad", "ridge+c*"), ("FS-Combo", "multirf+c*"), (VOTE_SET, "vote"), (VOTE_SET, "vote*")]
    extra, tabs = preseason_rows(train_df), []
    for t in MAIN_TARGETS:
        sub = eval_sample(train_df, t)
        for seed in seeds:
            tabs.append(_two_way(run_cv(sub, trials, specs, target=t, folds=make_folds(sub, seed), extra=extra), target=t, fold_seed=seed))
    return pd.concat(tabs, ignore_index=True)


# =====================================================================
# [단계: 진단] 학습곡선 · 오류 분석
# =====================================================================
LEARNING_SPECS = [("FS-Trad", "linear+c"), ("FS-Combo", "linear+c"), ("FS-Trad", "ridge+c"), ("FS-Combo", "rf+c")]


def learning_curve(sub, trials, target: str = PRIMARY_TARGET, fracs=(0.3, 0.45, 0.6, 0.8, 1.0)) -> pd.DataFrame:
    """학습 폴드의 일부만 써서 학습했을 때 학습 점수와 검증 점수(포지션 내부 R²)의 변화."""
    def one(tr_idx, va_idx, frac, seed):
        if frac < 1:
            tr_idx, _ = train_test_split(tr_idx, train_size=frac, random_state=seed, stratify=sub["combine_position"].to_numpy()[tr_idx])
        tr, va = sub.iloc[tr_idx], sub.iloc[va_idx]
        y, n_va = tr[target].to_numpy(float), len(va)
        both = pd.concat([va, tr])
        truth, pos = both[target].to_numpy(float), both["combine_position"].to_numpy()
        return [{
            "spec": k, "n_train": len(tr), "frac": frac,
            "train": _within_group_r2(truth[n_va:], p[n_va:], pos[n_va:]), "validation": _within_group_r2(truth[:n_va], p[:n_va], pos[:n_va]),
        } for k, p in _fit_predict(tr, both, y, trials, LEARNING_SPECS).items()]

    folds = make_folds(sub)[:10]  # 반복 2회분이면 곡선 모양을 보기에 충분하다
    parts = Parallel(n_jobs=-1)(delayed(one)(a, b, f, i) for f in fracs for i, (a, b) in enumerate(folds))
    d = pd.DataFrame([r for p in parts for r in p])
    out = d.groupby(["spec", "frac"], sort=False).agg(n_train=("n_train", "mean"), train=("train", "mean"), validation=("validation", "mean"), validation_std=("validation", "std"))
    return out.round(4).reset_index()


def mean_oof(res_one: dict, sub: pd.DataFrame) -> pd.DataFrame:
    """반복 5회의 폴드 밖 예측을 선수별로 평균한다."""
    o = pd.concat(res_one["oof"]).groupby("idx").agg(y=("y", "mean"), pred=("pred", "mean"))
    cols = ["nfl_id", "display_name", "combine_position", "sub_position", "draft_year", "draft_tier", "g_n_plays", "forty"]
    d = sub[cols].join(o)
    d["error"] = d["y"] - d["pred"]
    return d


def by_position(res: dict, sub: pd.DataFrame) -> pd.DataFrame:
    """포지션별 OOF R²(그 포지션 평균 대비)와 순위상관, 평균 잔차."""
    rows = []
    for name, r in res.items():
        for pos, g in mean_oof(r, sub).groupby("combine_position"):
            rows.append({
                "spec": name, "combine_position": pos, "n": len(g), "r2": round(float(r2_score(g["y"], g["pred"])), 3),
                "spearman": round(float(g["y"].corr(g["pred"], method="spearman")), 3) if name not in MEAN_MODELS else np.nan,
                "rmse": round(float(np.sqrt((g["error"] ** 2).mean())), 3), "mean_error": round(float(g["error"].mean()), 3),
            })
    return pd.DataFrame(rows)


def forty_missing_check(train_df, trials, n_boot: int = 2000) -> pd.DataFrame:
    """40야드를 뛰지 않은 선수에게 트래킹이 도움이 되는가: Phys-sel → Biomech-sel 제곱오차 감소율과 부트스트랩 95% 구간."""
    rows = []
    for t in MAIN_TARGETS:
        sub = eval_sample(train_df, t)
        res = run_cv(sub, trials, [("Phys-sel", "rf+c"), ("Biomech-sel", "rf+c")], target=t)
        before, after = ((mean_oof(res[f"{fs} | rf+c"], sub)["error"] ** 2).to_numpy() for fs in ("Phys-sel", "Biomech-sel"))
        miss, rng = sub["forty"].isna().to_numpy(), np.random.default_rng(config.SEED)
        for label, m in (("40야드 기록 있음", ~miss), ("40야드 기록 없음", miss)):
            idx = np.where(m)[0]
            b = rng.choice(idx, size=(n_boot, len(idx)), replace=True)
            lo, hi = np.percentile(1 - after[b].mean(axis=1) / before[b].mean(axis=1), [2.5, 97.5])
            rows.append({
                "target": t, "group": label, "n": len(idx), "rmse_phys_sel": round(float(np.sqrt(before[idx].mean())), 4),
                "rmse_biomech_sel": round(float(np.sqrt(after[idx].mean())), 4),
                "mse_reduction": round(float(1 - after[idx].mean() / before[idx].mean()), 3),
                "ci_low": round(float(lo), 3), "ci_high": round(float(hi), 3),
            })
    return pd.DataFrame(rows)


def largest_errors(oof: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    """예측보다 훨씬 높았던 선수와 낮았던 선수 (사후 오류 분석용, 노출 100플레이 이상만)."""
    d = oof[oof["g_n_plays"] >= 100].sort_values("error", ascending=False)
    out = pd.concat([d.head(n).assign(direction="예측보다 빠름"), d.tail(n).iloc[::-1].assign(direction="예측보다 느림")])
    cols = ["direction", "display_name", "sub_position", "draft_year", "draft_tier", "g_n_plays", "forty", "y", "pred", "error"]
    return out[cols].round(3).reset_index(drop=True)


# =====================================================================
# [단계: 해석] "40야드 외에 무엇이 경기 운동능력을 설명하는가"
# =====================================================================
def importance_comparison(sub, trials, target: str = PRIMARY_TARGET, n_rep: int = 5) -> pd.DataFrame:
    """하위 포지션 평균을 뺀 타깃에서 Lasso 계수 · RF/GB 불순도 중요도 · 순열 중요도를 같은 폴드로 비교한다.

    - 아무 정보가 없는 난수 열 `(random noise)`를 같이 넣는다. 이보다 낮은 피처는 중요하다고 볼 수 없다.
      불순도 중요도는 값이 촘촘한 연속형 피처라면 난수라도 0보다 커지기 때문에 이 기준선이 꼭 필요하다.
    - 순열 중요도는 검증 폴드에서 하위 포지션 안에서만 섞어 잰다 (하위 포지션 내부 R² 감소량, RF 기준).
    """
    cols = list(FEATURE_SETS["Interp"]["num"])
    noise = np.random.default_rng(config.SEED).normal(size=len(sub))

    def one(k, tr_idx, va_idx):
        tr, va = sub.iloc[tr_idx], sub.iloc[va_idx]
        y, yv = tr[target].to_numpy(float), va[target].to_numpy(float)
        resid, grp = y - _group_mean(tr, y, [tr], "sub_position")[0], va["sub_position"].to_numpy()
        pipe = build_matrix_pipeline("Interp", trials).fit(tr)
        # 하위 포지션 차이가 피처로 다시 들어오지 않도록 피처도 하위 포지션 평균을 뺀다 (학습 폴드 평균)
        raw = {n: pd.DataFrame(pipe.transform(f)[:, : len(cols)], columns=cols, index=f.index) for n, f in (("tr", tr), ("va", va))}
        mu = raw["tr"].groupby(tr["sub_position"]).mean()
        X, V = (np.column_stack([d - mu.reindex(f["sub_position"]).to_numpy(), noise[i]])
                for d, f, i in ((raw["tr"], tr, tr_idx), (raw["va"], va, va_idx)))
        X, V = np.nan_to_num(X), np.nan_to_num(V)
        sd = X.std(axis=0)
        inner = _inner_cv(tr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lasso, rf, gb = make_model("lasso", inner).fit(X / sd, resid), make_model("rf", inner).fit(X, resid), make_model("gb", inner).fit(X, resid)
        rng = np.random.default_rng(config.SEED + k)
        ref, drops = _within_group_r2(yv, rf.predict(V), grp), []
        for j in range(X.shape[1]):
            d = []
            for _ in range(n_rep):
                W = V.copy()
                W[:, j] = pd.Series(W[:, j]).groupby(grp).transform(lambda s: rng.permutation(s.to_numpy()))
                d.append(ref - _within_group_r2(yv, rf.predict(W), grp))
            drops.append(np.mean(d))
        return lasso.coef_, rf.model_.feature_importances_, gb.model_.feature_importances_, np.array(drops)

    parts = Parallel(n_jobs=-1)(delayed(one)(k, a, b) for k, (a, b) in enumerate(make_folds(sub)))
    L, F, G, P = (np.array(x) for x in zip(*parts))
    out = pd.DataFrame({
        "feature": cols + ["(random noise)"], "lasso_coef": L.mean(0), "lasso_selected": (np.abs(L) > 1e-8).mean(0),
        "rf_importance": F.mean(0), "gb_importance": G.mean(0), "perm_r2_drop": P.mean(0),
        "perm_se_corrected": np.sqrt((1 / len(P) + 1 / (config.CV_N_SPLITS - 1)) * P.var(0, ddof=1)),
    })
    score = {"lasso": out["lasso_coef"].abs(), "rf": out["rf_importance"], "gb": out["gb_importance"], "perm": out["perm_r2_drop"]}
    noise_row = out.index[-1]
    out["n_methods_above_noise"] = sum((s > s[noise_row]).astype(int) for s in score.values())
    out["mean_rank"] = np.mean([s.rank(ascending=False) for s in score.values()], axis=0)
    return out.round(4).sort_values("mean_rank").reset_index(drop=True)


def beyond_forty(sub: pd.DataFrame, target: str = PRIMARY_TARGET) -> pd.DataFrame:
    """하위 포지션과 40야드를 통제한 부분상관: 40야드 기록이 같은 선수끼리 비교해도 남는 신호인가."""
    cols = [c for c in FEATURE_SETS["Interp"]["num"] if c != "forty"]
    rows = []
    for c in ["forty"] + cols:
        d = sub[[target, "forty", c, "sub_position"]] if c != "forty" else sub[[target, "forty", "sub_position"]]
        d = d.dropna()
        g = d["sub_position"]
        w = d.drop(columns="sub_position").astype(float)
        w = w - w.groupby(g).transform("mean")
        x, y, ctrl = w[c], w[target], 0
        r_within = float(x.corr(y))
        if c != "forty":
            f = w["forty"]
            x, y, ctrl = x - f * (x @ f) / (f @ f), y - f * (y @ f) / (f @ f), 1
        r = float(x.corr(y))
        df = len(d) - g.nunique() - 1 - ctrl
        tval = r * np.sqrt(df / (1 - r**2))
        half = 1.96 / np.sqrt(df - 1)
        rows.append({
            "target": target, "feature": c, "n": len(d), "r_within_sub": round(r_within, 3), "r_given_forty": round(r, 3),
            "ci_low": round(float(np.tanh(np.arctanh(r) - half)), 3), "ci_high": round(float(np.tanh(np.arctanh(r) + half)), 3),
            "p_value": round(float(2 * stats.t.sf(abs(tval), df)), 4),
        })
    out = pd.DataFrame(rows)
    out["q_value"] = np.nan
    out.loc[1:, "q_value"] = _bh_q(out.loc[1:, "p_value"])
    return out.sort_values("r_given_forty", key=lambda s: -s.abs()).reset_index(drop=True)


# =====================================================================
# [단계: 최종 평가] Test 봉인 — 팀이 합의했을 때 한 번만
# =====================================================================
def evaluate_on_test(finals: dict[str, str], n_boot: int = 5000) -> pd.DataFrame:
    """봉인된 Test 102명(평가 가능 약 75명) 최종 평가. finals = {타깃: 최종 모델 이름}. `final_test.open_test`만 부른다.

    기준 모델은 항상 함께 보고한다. `*` 모델의 프리시즌 선수는 Train에서만 온다. 포지션별로는 7~18명뿐이라 쪼개지 않는다. 기준선들과의 차이는 같은 부트스트랩 표본에서 짝지어 구간을 구한다.
    """
    from src.modeling import final_test

    final_test.require_open()
    master = pd.read_parquet(config.PROCESSED_FILES["master_player_table"])
    train_df, test_df = create_or_load_test_split(master, overwrite=False)
    trials = pd.read_parquet(config.PROCESSED_FILES["combine_trials"])
    rows = []
    for t, final in finals.items():
        tr, te = eval_sample(train_df, t), eval_sample(test_df, t)
        y_te, pos, subpos = te[t].to_numpy(float), te["combine_position"].to_numpy(), te["sub_position"].to_numpy()
        specs = [("position_mean", "-"), ("sub_position_mean", "-"), ("Forty", "linear"), tuple(BASELINE.split(" | ")), tuple(final.split(" | "))]
        pred = _fit_predict(tr, te, tr[t].to_numpy(float), trials, list(dict.fromkeys(specs)), extra=preseason_rows(train_df), target=t)
        rng = np.random.default_rng(config.SEED)
        boots = [rng.integers(0, len(te), len(te)) for _ in range(n_boot)]
        score = {k: np.array([_within_group_r2(y_te[i], p[i], pos[i]) for i in boots]) for k, p in pred.items()}
        for name, p in pred.items():
            diff = score[final] - score[name]
            rows.append({
                "target": t, "model": name, "n_test": len(te),
                "rmse": round(float(np.sqrt(np.mean((y_te - p) ** 2))), 4), "mae": round(float(mean_absolute_error(y_te, p)), 4),
                "r2_overall": round(float(r2_score(y_te, p)), 4), "r2_within_pos": round(_within_group_r2(y_te, p, pos), 4),
                "ci_low": round(float(np.percentile(score[name], 2.5)), 4), "ci_high": round(float(np.percentile(score[name], 97.5)), 4),
                "r2_within_sub": round(_within_group_r2(y_te, p, subpos), 4),
                "final_minus_this_ci": "-" if name == final else f"[{np.percentile(diff, 2.5):.3f}, {np.percentile(diff, 97.5):.3f}]",
            })
    return pd.DataFrame(rows)


# =====================================================================
# [단계: 그림] 보고서용 그림 (영문 라벨: 한글 폰트 없는 환경에서도 깨지지 않게)
# =====================================================================
_BLUE, _ORANGE, _GREEN = "#257de0", "#f47230", "#0f8f6b"
_INK, _MUTED, _GRID = "#191919", "#666666", "#e3e3e3"
_TARGET_EN = {
    "g_smax_top5pct_mean": "Top speed", "g_amax_p99": "Peak acceleration (magnitude)", "g_accel_tan_p99": "Forward acceleration",
    "g_decel_tan_p99": "Braking", "g_centripetal_p99": "Lateral acceleration",
}


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _clean(ax, grid_axis: str = "x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(colors=_MUTED, length=0, labelsize=8)
    ax.grid(axis=grid_axis, color=_GRID, lw=0.6)
    ax.set_axisbelow(True)


def _save(fig, name: str, save: bool):
    if save:
        fig.savefig(config.fig_path(6, name), dpi=config.FIG_DPI)
    return fig


def plot_ladder(tab: pd.DataFrame, save: bool = True, x_min: float = -0.25):
    """타깃 2개(행) × 특징 집합(열)의 모델 사다리. 가로선은 기준 모델과의 차이의 보정 표준오차."""
    plt = _plt()
    order = LADDER[:4] + ["poly+c"] + LADDER[4:]
    sets = {**{fs: f"{n} ({label})" for (fs, n), label in zip(PLAN_NAMES.items(), ("official", "tracking", "A + B", "C + NGS"))},
            "FS-Core": "A + age + 5 reliable", "FS-Phys": "A + age, ratios", "FS-Biomech": "same + tracking"}
    fig, axes = plt.subplots(2, len(sets), figsize=(16, 7.4), sharex=True, sharey=True)
    for row, t in zip(axes, MAIN_TARGETS):
        d = tab[tab["target"] == t].set_index(["feature_set", "model"])
        base, sub_mean = d.loc[("FS-Trad", "ridge"), "r2_within_pos"], d.loc[("sub_position_mean", "-"), "r2_within_pos"]
        for ax, fs in zip(row, sets):
            for y, m in enumerate(order):
                if (fs, m) not in d.index:
                    continue
                r = d.loc[(fs, m)]
                if r["r2_within_pos"] < x_min:  # 축을 벗어난 값은 화살표와 숫자로 표시
                    ax.annotate(f"{r['r2_within_pos']:.2f}", (x_min, y), xytext=(14, 0), textcoords="offset points",
                                va="center", fontsize=8, color=_INK, arrowprops=dict(arrowstyle="->", color=_BLUE, lw=1.2))
                    continue
                ax.errorbar(r["r2_within_pos"], y, xerr=r["delta_se_corrected"], fmt="o", ms=6, color=_BLUE, elinewidth=1.2)
            ax.axvline(base, color=_INK, lw=1)
            ax.axvline(sub_mean, color=_ORANGE, lw=1.4, ls="--")
            ax.set_title(sets[fs], fontsize=9, color=_INK, loc="left")
            ax.set_yticks(range(len(order)), [MODEL_LABELS[_split_name(m)[0]] for m in order])
            ax.set_xlim(x_min, 0.33)
            _clean(ax)
        row[0].set_ylabel(_TARGET_EN[t], fontsize=10, color=_INK)
    axes[0, 0].invert_yaxis()
    fig.supxlabel("within-position R² (25 folds; bars: corrected SE of the difference from baseline)", fontsize=8, color=_MUTED)
    lines = [plt.Line2D([], [], color=_INK, lw=1), plt.Line2D([], [], color=_ORANGE, lw=1.4, ls="--")]
    fig.legend(lines, ["baseline: FS-A Ridge on raw features", "sub-position mean only (no combine data)"], loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    return _save(fig, "model_ladder", save)


def plot_subposition_check(ladder: pd.DataFrame, sub_tab: pd.DataFrame, improvement: pd.DataFrame, target: str = PRIMARY_TARGET, save: bool = True):
    """같은 예측을 포지션 안에서 잴 때와 하위 포지션 안에서 잴 때의 R² 비교."""
    plt = _plt()
    a, e, h = (d[d["target"] == target].set_index(["feature_set", "model"]) for d in (ladder, sub_tab, improvement))
    rows = [
        ("Sub-position mean only", a.loc[("sub_position_mean", "-")]),
        ("Position + 40-yd dash, Ridge", a.loc[("FS-Forty", "ridge+c")]),
        ("FS-A, Ridge (baseline)", a.loc[("FS-Trad", "ridge")]),
        ("FS-C, Random Forest", a.loc[("FS-Combo", "rf+c")]),
        ("Sub-position mean + 40-yd dash", e.loc[("FS-Forty", "ridge+s")]),
        ("Sub-position mean + FS-A", e.loc[("FS-Trad", "ridge+s")]),
        ("Final model", h.loc[tuple(FINAL_MODEL.split(" | "))]),
    ]
    y, h = np.arange(len(rows)), 0.36
    fig, ax = plt.subplots(figsize=(8, 4.1))
    for off, col, color, name in ((-h / 2, "r2_within_pos", _BLUE, "within position (DB, OL, DL, WR, TE)"),
                                  (h / 2, "r2_within_sub", _ORANGE, "within sub-position (EDGE, IDL, CB, S, ...)")):
        v = np.array([float(r[col]) for _, r in rows])
        ax.barh(y + off, v, height=h - 0.04, color=color, label=name)
        for yi, vi in zip(y + off, v):
            ax.text(max(vi, 0) + 0.004, yi, f"{vi + 0.0:.3f}", va="center", fontsize=8, color=_INK)
    ax.axvline(0, color=_MUTED, lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel(f"cross-validated R², {_TARGET_EN[target].lower()}", fontsize=8, color=_MUTED)
    _clean(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, "subposition_check", save)


def plot_tracking_increment(tab: pd.DataFrame, save: bool = True):
    """트래킹을 더했을 때 포지션 내부 R²의 변화. 가로선은 ±2 보정 표준오차(판정 기준)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
    titles = ("Plan sets: FS-A to FS-C", "With age and ratios: Phys to Biomech", "Compact sets")
    for ax, step, title in zip(axes, TRACKING_PAIRS, titles):
        d = tab[tab["step"] == step]
        for off, m, color, name in ((-0.22, TRACKING_MODELS[0], _BLUE, "Ridge"), (0, TRACKING_MODELS[1], _ORANGE, "Random Forest"),
                                    (0.22, TRACKING_MODELS[2], _GREEN, "Multi-output RF + preseason players")):
            r = d[d["model"] == m].set_index("target").reindex(list(TARGETS))
            ax.errorbar(r["delta_mean"], np.arange(len(r)) + off, xerr=2 * r["delta_se_corrected"], fmt="o", ms=6,
                        color=color, elinewidth=1.4, label=name)
        ax.axvline(0, color=_INK, lw=1)
        ax.set_title(title, fontsize=10, color=_INK, loc="left")
        ax.set_yticks(range(len(TARGETS)), [_TARGET_EN[t] for t in TARGETS])
        _clean(ax)
    axes[0].invert_yaxis()
    fig.supxlabel("change in within-position R² after adding tracking features (bars: ±2 corrected SE)", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    return _save(fig, "tracking_increment", save)


_IMPROVE_EN = [
    "Baseline: FS-A, Ridge on raw features", "Position-centered X and y", "Centered + preseason players", "Centered + preseason, FS-C",
    "Multi-output RF, FS-A", "Multi-output RF, FS-C", "Multi-output RF, Biomech", "Multi-output RF, FS-C + preseason",
    "Average of Ridge and multi-output RF", "Final: average + preseason players", "Bagged Ridge, FS-A", "Bagged Ridge, FS-C",
    "PCA + Ridge", "Kernel PCA + Ridge", "K-means distances + Ridge", "PCA-rotated RF",
]


def plot_improvement(tab: pd.DataFrame, save: bool = True):
    """강의 기법별 점수. 왼쪽 점일수록 나쁘고, 세로선은 기준 모델이다."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    for ax, t in zip(axes, MAIN_TARGETS):
        d = tab[tab["target"] == t].set_index(["feature_set", "model"])
        keys = [i[2:] for i in IMPROVEMENTS]
        for col, color, name in (("r2_within_pos", _BLUE, "within position"), ("r2_within_sub", _ORANGE, "within sub-position")):
            v = [d.loc[k, col] for k in keys]
            ax.axvline(v[0], color=color, lw=1, ls="--")
            ax.plot(v, range(len(v)), "o", ms=7, color=color, label=name)
        ax.axvline(0, color=_MUTED, lw=0.8)
        ax.set_yticks(range(len(keys)), _IMPROVE_EN)
        ax.set_title(_TARGET_EN[t], fontsize=10, color=_INK, loc="left")
        _clean(ax)
    axes[0].invert_yaxis()
    fig.supxlabel("cross-validated R² (dashed lines: baseline)", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    return _save(fig, "improvement", save)


def plot_nonlinear(tab: pd.DataFrame, save: bool = True, x_min: float = -0.13):
    """같은 특징 집합의 Ridge와 비교한 비선형 모델의 R² 차이. 가로선은 보정 표준오차 2배."""
    plt = _plt()
    names = [m for m in NONLINEAR if m[0] != "ridge+c"]
    head = {"FS-Mini": "4 features", "FS-Trad": "FS-A (official)", "FS-Combo": "FS-C (A + tracking)"}
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.4), sharex=True, sharey=True)
    for row, t in zip(axes, MAIN_TARGETS):
        for ax, fs in zip(row, NONLINEAR_SETS):
            d = tab[(tab["target"] == t) & (tab["feature_set"] == fs)].set_index("model")
            for y, (m, *_) in enumerate(names):
                if m not in d.index:
                    ax.text(0.004, y, "not run", fontsize=7, color=_MUTED, va="center")
                    continue
                v, se = d.loc[m, "delta_mean"], d.loc[m, "delta_se_corrected"]
                if v < x_min:
                    ax.text(x_min, y, f"◀ {v:.2f}", fontsize=8, color=_BLUE, va="center")
                    continue
                ax.errorbar(v, y, xerr=2 * se, fmt="o", ms=6, color=_BLUE, mfc=_BLUE if abs(v) > 2 * se else "white", elinewidth=1.2)
            ax.axvline(0, color=_INK, lw=1)
            ax.set_title(f"{_TARGET_EN[t]}\n{head[fs]}, Ridge R² = {d.loc['ridge+c', 'r2_within_pos']:.3f}", fontsize=9, color=_INK, loc="left")
            _clean(ax)
    axes[0, 0].set_yticks(range(len(names)), [m[3] for m in names])
    axes[0, 0].set_xlim(x_min - 0.02, 0.13)
    axes[0, 0].invert_yaxis()
    fig.supxlabel("difference in within-position R² from Ridge on the same features (bars: 2 corrected SE, filled: beyond 2 SE)", fontsize=8, color=_MUTED)
    fig.tight_layout(rect=(0, 0.01, 1, 1))
    return _save(fig, "nonlinear", save)


def plot_learning_curve(tab: pd.DataFrame, save: bool = True, y_min: float = -0.6):
    """학습 인원에 따른 학습 점수와 검증 점수. 둘의 간격이 과적합의 크기다."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(LEARNING_SPECS), figsize=(12, 3.4), sharey=True)
    for ax, (fs, m) in zip(axes, LEARNING_SPECS):
        d = tab[tab["spec"] == f"{fs} | {m}"].sort_values("n_train")
        for col, color, name in (("train", _ORANGE, "training score"), ("validation", _BLUE, "validation score")):
            ax.plot(d["n_train"], d[col], color=color, lw=2, marker="o", ms=5, label=name)
        ax.axhline(0, color=_MUTED, lw=0.8)
        ax.set_ylim(y_min, 1.06)
        ax.set_title(f"{PLAN_NAMES[fs]}, {MODEL_LABELS[_split_name(m)[0]]}", fontsize=10, color=_INK, loc="left")
        low = d[d["validation"] < y_min]
        if len(low):
            ax.text(0.03, 0.03, f"validation below the axis\n({low['validation'].iloc[-1]:.2f} at n = {low['n_train'].iloc[-1]:.0f})", transform=ax.transAxes, fontsize=8, color=_INK)
        _clean(ax, "y")
    axes[0].set_ylabel("within-position R²", fontsize=8, color=_MUTED)
    fig.supxlabel("number of training players", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    return _save(fig, "learning_curve", save)


def plot_residuals(oofs: dict[str, pd.DataFrame], save: bool = True):
    """잔차 vs 예측(왼쪽), 포지션별 잔차 분포(가운데), 잔차 vs 출전 플레이 수(오른쪽)."""
    plt = _plt()
    fig, axes = plt.subplots(len(oofs), 3, figsize=(12, 3.3 * len(oofs)), squeeze=False)
    for row, (t, d) in zip(axes, oofs.items()):
        row[0].scatter(d["pred"], d["error"], s=20, color=_BLUE, alpha=0.7, edgecolor="white", lw=0.4)
        row[0].set_xlabel("prediction", fontsize=8, color=_MUTED)
        row[0].set_ylabel(f"{_TARGET_EN[t]}\nresidual", fontsize=9, color=_INK)
        box = row[1].boxplot([d.loc[d["combine_position"] == p, "error"] for p in config.POSITION_GROUPS],
                             tick_labels=config.POSITION_GROUPS, widths=0.5, patch_artist=True, flierprops=dict(ms=3, mec=_MUTED))
        for b in box["boxes"]:
            b.set(facecolor="#d3e5f9", edgecolor=_BLUE)
        for m in box["medians"]:
            m.set(color=_INK, lw=1.5)
        row[2].scatter(d["g_n_plays"], d["error"], s=20, color=_BLUE, alpha=0.7, edgecolor="white", lw=0.4)
        row[2].set_xscale("log")
        row[2].set_xlabel("rookie plays tracked (log scale)", fontsize=8, color=_MUTED)
        for ax in row:
            ax.axhline(0, color=_INK, lw=0.8)
            _clean(ax, "y")
    fig.tight_layout()
    return _save(fig, "residuals", save)


def plot_importance(imp: pd.DataFrame, save: bool = True, top: int = 12):
    """중요도 4종 비교. 점선은 아무 정보가 없는 난수 열의 값이다."""
    plt = _plt()
    keep = imp[imp["feature"] != "(random noise)"].head(top)
    noise = imp[imp["feature"] == "(random noise)"].iloc[0]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.2), sharey=True)
    for ax, (col, title) in zip(axes, (("perm_r2_drop", "Permutation (RF)"), ("lasso_coef", "Lasso |coefficient|"),
                                       ("rf_importance", "RF impurity"), ("gb_importance", "GB impurity"))):
        v = keep[col].abs() if col == "lasso_coef" else keep[col]
        ax.barh(keep["feature"], v, height=0.6, color=_BLUE)
        if col == "perm_r2_drop":
            ax.errorbar(v, keep["feature"], xerr=keep["perm_se_corrected"], fmt="none", ecolor=_INK, elinewidth=1)
        ax.axvline(abs(noise[col]) if col == "lasso_coef" else noise[col], color=_ORANGE, lw=1.4, ls="--")
        ax.axvline(0, color=_MUTED, lw=0.8)
        ax.set_title(title, fontsize=10, color=_INK, loc="left")
        ax.locator_params(axis="x", nbins=4)
        _clean(ax)
    axes[0].invert_yaxis()
    fig.legend([plt.Line2D([], [], color=_ORANGE, lw=1.4, ls="--")], ["random-noise column"], loc="upper center", fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, "importance", save)


# =====================================================================
# [단계: 저장] Stage 6 전체 실행
# =====================================================================
TABLE_NAMES = (
    "target_reliability", "model_ladder", "feature_set_steps", "feature_blocks", "tracking_increment", "subposition_check",
    "improvement", "improvement_repeats", "nonlinear",
    "per_position", "per_position_scores", "imputers", "sensitivity", "learning_curve", "by_position", "forty_missing",
    "importance", "beyond_forty", "largest_errors", "oof_predictions", "final_models",
)


def run_stage6(save: bool = True) -> dict[str, pd.DataFrame]:
    """Stage 6 전체 실행: 실험 A~H, 진단, 해석, 표·그림 저장. Test는 쓰지 않는다. (맥북 기준 약 30~60분)"""
    config.ensure_dirs()
    train_df, trials = load_stage6_inputs()
    sub = eval_sample(train_df)
    print(f"[확인된 결과] Stage 6 평가 표본: Train {len(train_df)}명 중 {len(sub)}명 "
          f"{sub['combine_position'].value_counts().to_dict()} | Test 봉인")
    out = {"target_reliability": target_reliability(train_df)}

    ladder, steps, _ = exp_ladder(train_df, trials)
    out["model_ladder"], out["feature_set_steps"] = ladder, steps
    for t in MAIN_TARGETS:
        d = ladder[ladder["target"] == t]
        print(f"[확인된 결과] 실험 A ({TARGETS[t]}): 후보 {len(d) - 1}개 중 기준 대비 우위 {int((d['verdict'] == '우위').sum())}개 -> 사다리 선택: {choose_final(d)}")
    out["improvement"], res_h = exp_improvement(train_df, trials)
    out["improvement_repeats"] = exp_improvement_repeats(train_df, trials)
    out["nonlinear"] = exp_nonlinear(train_df, trials)
    nl = out["nonlinear"][out["nonlinear"]["verdict"] != "기준"]
    print(f"[확인된 결과] 비선형 회귀: 같은 특징의 Ridge와 비교 {len(nl)}건 중 우위 {int((nl['verdict'] == '우위').sum())}건, 열위 {int((nl['verdict'] == '열위').sum())}건")
    finals = {t: FINAL_MODEL for t in MAIN_TARGETS}
    for t in MAIN_TARGETS:
        a, b = (res_h[t][k]["r2_within_pos_folds"].mean() for k in (BASELINE, FINAL_MODEL))
        print(f"[확인된 결과] 실험 H ({TARGETS[t]}): 포지션 내부 R² {a:.3f} -> {b:.3f} ({FINAL_MODEL})")
    out["final_models"] = pd.DataFrame([{"target": t, "baseline": BASELINE, "final_model": f} for t, f in finals.items()])
    out["feature_blocks"] = exp_blocks(train_df, trials)
    out["tracking_increment"], _ = exp_tracking(train_df, trials)
    n_up = int((out["tracking_increment"]["verdict"] == "우위").sum())
    print(f"[확인된 결과] 실험 C: 트래킹 순수 증분 {len(out['tracking_increment'])}건 중 우위 {n_up}건, "
          f"q < 0.05 {int((out['tracking_increment']['q_value'] < 0.05).sum())}건")
    out["subposition_check"] = exp_subposition(train_df, trials)
    out["per_position"], out["per_position_scores"] = exp_per_position(train_df, trials)

    # 결측 3종 비교 후보: 기준 모델 + FS-C에서 주 타깃 점수가 가장 높은 단일 모델(Stacking 제외)
    c = ladder[(ladder["target"] == PRIMARY_TARGET) & (ladder["feature_set"] == "FS-Combo") & (ladder["model"] != "stack")]
    best_c = c.loc[c["r2_within_pos"].idxmax(), "model"]
    out["imputers"] = exp_imputers(train_df, trials, [BASELINE, f"FS-Combo | {best_c}"])
    out["sensitivity"] = exp_sensitivity(train_df, trials)
    out["learning_curve"] = learning_curve(sub, trials)
    out["forty_missing"] = forty_missing_check(train_df, trials)

    samples = {t: eval_sample(train_df, t) for t in MAIN_TARGETS}
    out["by_position"] = pd.concat([
        by_position({k: res_h[t][k] for k in ("sub_position_mean", BASELINE, FINAL_MODEL)}, samples[t]).assign(target=t) for t in MAIN_TARGETS
    ], ignore_index=True)
    out["importance"] = pd.concat([importance_comparison(samples[t], trials, t).assign(target=t) for t in MAIN_TARGETS], ignore_index=True)
    out["beyond_forty"] = pd.concat([beyond_forty(samples[t], t) for t in MAIN_TARGETS], ignore_index=True)
    oofs = {t: mean_oof(res_h[t][finals[t]], samples[t]) for t in MAIN_TARGETS}
    out["largest_errors"] = pd.concat([largest_errors(d).assign(target=t) for t, d in oofs.items()], ignore_index=True)
    out["oof_predictions"] = pd.concat([d.round(4).assign(target=t) for t, d in oofs.items()], ignore_index=True)

    if save:
        for name in TABLE_NAMES:
            out[name].to_csv(config.TABLES_DIR / f"6_{name}.csv", index=False)
        plot_all(out, save=True)
        print(f"[확인된 결과] Stage 6 표 {len(TABLE_NAMES)}종 · 그림 8종 저장 -> reports/")
    return out


def plot_all(out: dict[str, pd.DataFrame], save: bool = False):
    plot_ladder(out["model_ladder"], save=save)
    plot_subposition_check(out["model_ladder"], out["subposition_check"], out["improvement"], save=save)
    plot_improvement(out["improvement"], save=save)
    plot_nonlinear(out["nonlinear"], save=save)
    plot_tracking_increment(out["tracking_increment"], save=save)
    plot_learning_curve(out["learning_curve"], save=save)
    plot_residuals({t: out["oof_predictions"][out["oof_predictions"]["target"] == t] for t in MAIN_TARGETS}, save=save)
    plot_importance(out["importance"][out["importance"]["target"] == PRIMARY_TARGET], save=save)


def load_or_run(force: bool = False) -> dict[str, pd.DataFrame]:
    """저장된 6_*.csv가 모두 있으면 읽고, 없거나 force=True면 전체를 다시 실행한다 (노트북용).

    코드나 입력 데이터를 바꿨다면 저장된 표가 옛 결과이므로 force=True로 다시 실행할 것.
    """
    paths = {n: config.TABLES_DIR / f"6_{n}.csv" for n in TABLE_NAMES}
    if force or not all(p.exists() for p in paths.values()):
        return run_stage6(save=True)
    print("[안내] 저장된 Stage 6 표를 읽었습니다. 다시 계산하려면 load_or_run(force=True) (약 30~60분)")
    return {n: pd.read_csv(p) for n, p in paths.items()}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_stage6(save=True)
