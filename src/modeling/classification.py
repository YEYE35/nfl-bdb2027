"""[컴바인 → 커리어] Stage 7 — 분류: 드래프트 전 정보로 드래프트 티어와 루키 시즌 주전 여부 예측.

과제 1 `draft_tier` : 1–3라운드 / 4–7라운드 / 미지명(UDFA) 3클래스. 대표 지표 macro-F1.
과제 2 `starter_flag`: 포지션 안에서 루키 정규시즌 스냅 상위 1/3인가 (이진, 양성 33%). 대표 지표 average precision(AP).

입력: Stage 4 `master_player_table`(Train 408명만) + Stage 2 `combine_trials`
산출: reports/tables/7_*.csv, reports/figures/7_*.png

절대 규칙 (Stage 6과 같다):
- **Test 102명은 이 모듈에서 열지 않는다.** 최종 평가는 `final_test.py`에서 Stage 6·5단계와 함께 한 번만 한다.
- 전처리·주전 기준(스냅 컷)·하이퍼파라미터·임계값·Stacking 블렌더는 바깥 폴드의 학습 부분에서만 정한다 (중첩 CV).
- 드래프트 결과 컬럼은 입력에 넣지 않는다. 과제 2에서도 실제 티어 대신 과제 1 모델이 예측한 확률만 쓴다.
- NGS 점수는 다른 모델이 만든 종합 평가라 벤치마크(FS-D)에만 쓰고, 최종 모델 후보에서는 뺀다.

강의에서 가져온 것:
- Lec2 p49·p60–66 유사도 특징, 중첩 격자 탐색, Test 1회 평가와 95% 신뢰구간 | Lec3 p12 불균형에서 accuracy 대신 F1
- Lec3 p20–24 임계값은 학습 폴드의 교차검증 점수로 고르고, 양성이 드물면 PR 곡선으로 본다
- Lec3 p28–30 OvR/OvO, p33–36 정규화 혼동행렬과 개별 오류 분석, p40–41 ClassifierChain
- Lec4 p40–44 학습곡선, p55–69 로지스틱·Softmax, p50 ℓ1로 특징 고르기 | Lec5 p16–22 선형/다항/RBF SVM
- Lec7 p8–12 soft voting, p20–21 OOB, p26–27 랜덤포레스트, p31–38 AdaBoost, p44–46 조기 종료, p48–51 Stacking
- Lec8 p14 PCA, Lec9 p29–31 군집 특징 (k는 격자 탐색으로 고른다)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, log_loss, precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src import config
from src.features.game_targets import RelativeTargetEncoder
from src.features.preprocessing import create_or_load_test_split
from src.modeling.regression import (
    _BLUE, _INK, _MUTED, _ORANGE, FEATURE_SETS, OOBForest, RBFSimilarity, _bh_q, _clean, _delta_columns, _plt, _tuned_clone,
    build_matrix_pipeline, load_stage6_inputs,
)

# =====================================================================
# [단계: 실험 정의]
# =====================================================================
TIERS = ("1-3R", "4-7R", "UDFA")
METRIC = {"tier": "macro_f1", "starter": "ap"}
METRICS = {"tier": ["macro_f1", "accuracy", "two_step_error", "log_loss"], "starter": ["ap", "roc_auc", "log_loss"]}
BASELINE = {"tier": "FS-Trad | softmax", "starter": "FS-Trad | softmax"}

LADDER = {
    "tier": ["softmax", "svmlin_ovr", "svmlin_ovo", "svmrbf_ovr", "svmrbf_ovo", "rf", "ada", "gb", "vote", "stack"],
    "starter": ["softmax", "svmlin_ovo", "svmrbf_ovo", "rf", "ada", "gb", "vote", "stack", "chain", "tier_prob"],
}
PLAN_SETS = ["FS-Trad", "FS-Track", "FS-Combo", "FS-Combo+NGS"]     # 계획서 FS-A/B/C/D
META_SETS = ["Trad+Meta", "FS-Combo+Meta"]                          # A와 C에 드래프트 나이·파워5 학교 여부를 더한 것
SET_LABELS = {
    "FS-Trad": "FS-A (official)", "FS-Track": "FS-B (tracking)", "FS-Combo": "FS-C (A + B)", "FS-Combo+NGS": "FS-D (C + NGS)",
    "Trad+Meta": "FS-A + age, school", "FS-Combo+Meta": "FS-C + age, school",
}
BLOCK_SETS = ["Trad+Age", "Trad+School", "Trad+Meta", "Trad+Miss", "Trad+Sub", "Trad+Skill", "Trad+FV", "Trad+FPCA", "Trad+Arch", "FS-Phys", "Trad+NGS"]
MODEL_LABELS = {
    "softmax": "Softmax / Logistic", "svmlin_ovr": "SVM linear, OvR", "svmlin_ovo": "SVM linear, OvO", "svmrbf_ovr": "SVM RBF, OvR",
    "svmrbf_ovo": "SVM RBF, OvO", "rf": "Random Forest", "ada": "AdaBoost", "gb": "Gradient Boosting", "vote": "Soft voting", "stack": "Stacking",
    "chain": "Classifier chain", "tier_prob": "Tier probabilities only",
}
VOTE_MEMBERS = ("softmax", "rf", "gb")
STACK_MEMBERS = ("softmax", "rf", "gb", "svmrbf_ovo")
SECOND_STAGE = ("stack", "chain", "tier_prob", "rank")
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


class OOBForestClassifier(BaseEstimator, ClassifierMixin):
    """OOB 확률의 로그손실로 하이퍼파라미터를 고르는 랜덤포레스트 (클래스 가중치 사용)."""

    GRID = [(mf, leaf) for mf in (0.2, 0.5) for leaf in (5, 15)]

    def fit(self, X, y):
        best = np.inf
        for mf, leaf in self.GRID:
            rf = RandomForestClassifier(
                n_estimators=200, max_features=mf, min_samples_leaf=leaf, class_weight="balanced",
                oob_score=True, random_state=config.SEED, n_jobs=1,
            ).fit(X, y)
            loss = log_loss(y, np.nan_to_num(rf.oob_decision_function_, nan=1 / len(rf.classes_)))
            if loss < best:
                best, self.model_, self.best_params_ = loss, rf, {"max_features": mf, "min_samples_leaf": leaf}
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def tuned(self):
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=config.SEED, n_jobs=1, **self.best_params_)


class _Boost(BaseEstimator, ClassifierMixin):
    """나무 수가 정해진 GradientBoosting에 클래스 균형 가중치를 얹은 것."""

    def __init__(self, n=100, depth=1):
        self.n, self.depth = n, depth

    def fit(self, X, y):
        self.model_ = GradientBoostingClassifier(
            n_estimators=self.n, max_depth=self.depth, learning_rate=0.05, subsample=0.7, max_features=0.5,
            min_samples_leaf=10, random_state=config.SEED,
        ).fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class _Ada(BaseEstimator, ClassifierMixin):
    """깊이 1 나무(스텀프) AdaBoost. 클래스 균형은 시작 표본 가중치로 맞춘다 (SAMME, Lec7 p31–38)."""

    def __init__(self, n_estimators=50, learning_rate=0.1):
        self.n_estimators, self.learning_rate = n_estimators, learning_rate

    def fit(self, X, y):
        self.model_ = AdaBoostClassifier(
            DecisionTreeClassifier(max_depth=1), n_estimators=self.n_estimators, learning_rate=self.learning_rate, random_state=config.SEED,
        ).fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


class BoostCVClassifier(BaseEstimator, ClassifierMixin):
    """안쪽 CV의 로그손실이 가장 낮은 나무 수(조기 종료 지점)와 깊이를 고른다."""

    N_MAX = 150

    def __init__(self, cv=None):
        self.cv = cv

    def fit(self, X, y):
        best = np.inf
        for depth in (1, 3):
            curve = np.zeros(self.N_MAX)
            for a, b in self.cv:
                g = _Boost(self.N_MAX, depth).fit(X[a], y[a]).model_
                w = compute_sample_weight("balanced", y[b])
                curve += [log_loss(y[b], p, sample_weight=w) for p in g.staged_predict_proba(X[b])]
            k = int(curve.argmin())
            if curve[k] < best:
                best, self.best_params_ = curve[k], {"n": k + 1, "depth": depth}
        self.model_ = _Boost(**self.best_params_).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def tuned(self):
        return _Boost(**self.best_params_)


class OrdinalClassifier(BaseEstimator, ClassifierMixin):
    """순서가 있는 세 등급을 "1등급 밖인가", "3등급인가" 두 이진 문제로 나눈다 (Lec3 p27–30의 이진 분해).

    이진 문제는 가중치 없이 학습해 확률을 얻고, 등급 확률을 학습 폴드의 등급 비율로 나눠 클래스 균형을 맞춘다.
    """

    def __init__(self, cv=None):
        self.cv = cv

    def fit(self, X, y):
        self.classes_, self.prior_ = np.arange(3), np.bincount(y, minlength=3) / len(y)
        search = GridSearchCV(LogisticRegression(max_iter=5000), {"C": C_GRID}, cv=self.cv, scoring="neg_log_loss")
        self.models_ = [clone(search).fit(X, (y >= k).astype(int)).best_estimator_ for k in (1, 2)]
        return self

    def predict_proba(self, X):
        a, b = (m.predict_proba(X)[:, 1] for m in self.models_)
        b = np.minimum(a, b)
        p = np.clip(np.column_stack([1 - a, a - b, b]), 1e-6, None) / self.prior_
        return p / p.sum(axis=1, keepdims=True)

    def tuned(self):
        return clone(self)


def continuous_label(tr: pd.DataFrame, task: str) -> np.ndarray:
    """등급으로 자르기 전의 연속 라벨을 0–1 순위로 바꾼 것. 지명 순위(미지명은 맨 끝) 또는 포지션 안 스냅 순위."""
    if task == "tier":
        return tr["draft_overall_pick"].fillna(300).rank(pct=True).to_numpy(float)
    return tr.groupby("combine_position")["rookie_snaps_reg"].rank(pct=True).to_numpy(float)


def best_class_weights(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """학습 폴드의 교차검증 점수에서 macro-F1이 가장 높은 등급별 배수 (Lec3 p20–22의 임계값 선택을 3클래스로 넓힌 것)."""
    grid = np.exp(np.linspace(-0.6, 0.6, 13))
    cand = [(f1_score(y, (s * [1, u, v]).argmax(axis=1), average="macro"), -abs(np.log(u)) - abs(np.log(v)), u, v) for u in grid for v in grid]
    _, _, u, v = max(cand)
    return np.array([1, u, v])


def make_model(kind: str, inner_cv: list, task: str):
    """모델 이름 → 학습 폴드 안에서 하이퍼파라미터를 고르는 분류기. 불균형은 모두 class_weight="balanced"로 다룬다."""
    logit = LogisticRegression(class_weight="balanced", max_iter=5000)
    score = {"tier": "f1_macro", "starter": "average_precision"}[task]
    if kind == "rf":
        return OOBForestClassifier()
    if kind == "gb":
        return BoostCVClassifier(cv=inner_cv)
    if kind == "ordinal":
        return OrdinalClassifier(cv=inner_cv)
    svc = dict(class_weight="balanced", random_state=config.SEED)
    rbf = {"C": [0.3, 1, 3], "gamma": [0.003, 0.01, 0.03]}
    est, grid, score = {
        "softmax": (logit, {"C": C_GRID}, "neg_log_loss"),
        "softmax_nw": (LogisticRegression(max_iter=5000), {"C": C_GRID}, "neg_log_loss"),
        "softmax_l1": (LogisticRegression(penalty="l1", solver="saga", class_weight="balanced", max_iter=3000, tol=1e-3, random_state=config.SEED),  # 특징을 자동으로 고르는 로지스틱 (Lec4 p50·p64)
                       {"C": [0.03, 0.06, 0.1, 0.2, 0.4]}, "neg_log_loss"),
        "svmlin_ovr": (OneVsRestClassifier(SVC(kernel="linear", **svc)), {"estimator__C": [0.003, 0.01, 0.03, 0.1]}, score),
        "svmlin_ovo": (SVC(kernel="linear", **svc), {"C": [0.003, 0.01, 0.03, 0.1]}, score),
        "svmrbf_ovr": (OneVsRestClassifier(SVC(**svc)), {f"estimator__{k}": v for k, v in rbf.items()}, score),
        "svmrbf_ovo": (SVC(**svc), rbf, score),
        "svmpoly_ovo": (SVC(kernel="poly", coef0=1.0, **svc), {"C": [0.003, 0.03, 0.3], "degree": [2, 3]}, score),  # Lec5 p16–17
        "ada": (_Ada(), {"n_estimators": [50, 150], "learning_rate": [0.1, 0.5]}, score),
        # Lec8·Lec9 전처리: PCA 축 수와 군집 수 k를 격자 탐색으로 고른다
        "softmax_pca": (Pipeline([("s", StandardScaler()), ("pca", PCA(random_state=config.SEED)), ("clf", logit)]),
                        {"pca__n_components": [3, 6, 10], "clf__C": [0.01, 0.1, 1.0]}, "neg_log_loss"),
        "softmax_rbfsim": (Pipeline([  # 유사도 특징 (Lec5 p18–20)
            ("s", StandardScaler()), ("u", FeatureUnion([("x", FunctionTransformer()), ("sim", RBFSimilarity())])),
            ("s2", StandardScaler()), ("clf", logit)]),
            {"u__sim__k": [5, 15], "u__sim__gamma": [0.003, 0.01, 0.03], "clf__C": [0.003, 0.01, 0.03]}, "neg_log_loss"),
        "softmax_kmeans": (Pipeline([
            ("s", StandardScaler()),
            ("u", FeatureUnion([("x", FunctionTransformer()), ("km", KMeans(n_init=5, random_state=config.SEED))])),
            ("s2", StandardScaler()), ("clf", logit)]),
            {"u__km__n_clusters": [3, 5, 10, 20], "clf__C": [0.003, 0.01, 0.03]}, "neg_log_loss"),
    }[kind]
    return GridSearchCV(est, grid, cv=inner_cv, scoring=score, n_jobs=1)


def _tuned(est):
    """학습이 끝난 분류기에서 고른 하이퍼파라미터만 남긴 새 모델."""
    return est.tuned() if hasattr(est, "tuned") else clone(est.best_estimator_)


def _scores(est, X) -> np.ndarray:
    """클래스별 점수. 확률이 있으면 확률, SVM이면 decision_function(이진은 2열로 맞춘다)."""
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)
    s = est.decision_function(X)
    return np.column_stack([-s, s]) if s.ndim == 1 else s


# =====================================================================
# [단계: 데이터] 라벨과 폴드
# =====================================================================
def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train 408명 전원을 쓴다. 두 라벨 모두 경기 노출과 무관하게 전원에게 있다."""
    train_df, trials = load_stage6_inputs()
    return train_df.reset_index(drop=True), trials


def make_folds(df: pd.DataFrame, seed: int = config.SEED, n_repeats: int = config.CV_N_REPEATS) -> list:
    """포지션 × 티어로 층화한 5-fold × 반복. 두 과제가 같은 폴드를 쓴다 (Lec2 p28–30)."""
    cv = RepeatedStratifiedKFold(n_splits=config.CV_N_SPLITS, n_repeats=n_repeats, random_state=seed)
    return list(cv.split(df, df["combine_position"] + df["draft_tier"]))


def make_labels(tr: pd.DataFrame, frames: list[pd.DataFrame], task: str) -> list[np.ndarray]:
    """과제 라벨. 주전 기준(포지션별 스냅 상위 1/3 컷)은 학습 폴드에서만 정한다."""
    if task == "tier":
        return [f["draft_tier"].map({c: i for i, c in enumerate(TIERS)}).to_numpy(int) for f in frames]
    enc = RelativeTargetEncoder().fit(tr)
    return [enc.transform(f)["starter_flag"].astype(int).to_numpy() for f in frames]


# =====================================================================
# [단계: 학습·예측] 폴드 하나
# =====================================================================
def _fit_predict(tr, va, trials, task: str, specs: list[tuple[str, str]], oof_for: tuple = ()) -> tuple[dict, dict]:
    """학습 폴드로만 [전처리 → 모델]을 학습하고 검증 폴드의 클래스별 점수를 낸다.

    oof_for에 든 모델은 학습 폴드 안에서 교차검증한 점수도 돌려준다 (임계값 선택용).
    """
    y = make_labels(tr, [tr], task)[0]
    inner = list(StratifiedKFold(5, shuffle=True, random_state=config.SEED).split(np.zeros(len(tr)), y))
    matrices, fitted, oofs = {}, {}, {}

    def members(kind, names):
        """앙상블 구성원에 앙상블과 같은 접미사(`+c`)를 붙인다."""
        return [m + kind[len(kind.removesuffix("+c")):] for m in names]

    def matrix(fs, kind):
        """`+c`면 X에서 학습 폴드의 포지션 중앙값을 뺀다 (Stage 6과 같은 방식). 랜덤포레스트는 결측을 그대로 받는다."""
        center, native = "combine_position" if kind.endswith("+c") else None, kind.removesuffix("+c") == "rf"
        if (fs, native, center) not in matrices:
            pipe = build_matrix_pipeline(fs, trials, "none" if native else "group_median", center=center)
            matrices[(fs, native, center)] = (pipe.fit_transform(tr), pipe.transform(va))
        return matrices[(fs, native, center)]

    def fit(fs, kind):
        if (fs, kind) not in fitted:
            X, V = matrix(fs, kind)
            est = make_model(kind.removesuffix("+c"), inner, task).fit(X, y)
            fitted[(fs, kind)] = (est, _scores(est, V))
        return fitted[(fs, kind)]

    def oof(fs, kind):
        """고른 하이퍼파라미터로 안쪽 폴드 밖 점수를 만든다 (Lec3 p20의 cross_val_predict와 같은 일)."""
        if (fs, kind) not in oofs:
            base = kind.removesuffix("+c")
            if base == "vote":
                oofs[(fs, kind)] = np.mean([oof(fs, m) for m in members(kind, VOTE_MEMBERS)], axis=0)
            elif base in SECOND_STAGE:
                Z, _, blend = second_stage(fs, kind)
                z = np.empty((len(y), 2 if task == "starter" else 3))
                for a, b in inner:
                    z[b] = clone(blend.best_estimator_).fit(Z[a], y[a]).predict_proba(Z[b])
                oofs[(fs, kind)] = z
            else:
                est, X = _tuned(fit(fs, kind)[0]), matrix(fs, kind)[0]
                parts = [(b, _scores(clone(est).fit(X[a], y[a]), X[b])) for a, b in inner]
                z = np.empty((len(y), parts[0][1].shape[1]))
                for b, s in parts:
                    z[b] = s
                oofs[(fs, kind)] = z
        return oofs[(fs, kind)]

    def second_stage(fs, kind):
        """1단계 모델의 폴드 밖 예측을 입력으로 쓰는 모델: (2단계 학습 입력, 검증 입력, 학습된 2단계 모델)"""
        base = kind.removesuffix("+c")
        if base == "stack":  # Lec7 p48–51
            ms = members(kind, STACK_MEMBERS)
            Z, W = np.hstack([oof(fs, m) for m in ms]), np.hstack([fit(fs, m)[1] for m in ms])
        elif base == "rank":  # 등급으로 자르기 전의 순위를 회귀로 맞힌 뒤 등급으로 바꾼다
            r, (X, V), (N, M) = continuous_label(tr, task), matrix(fs, kind), matrix(fs, members(kind, ["rf"])[0])
            ridge, forest = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X, r), OOBForest().fit(N, r)
            Z, W = np.empty((len(r), 2)), np.column_stack([ridge.predict(V), forest.predict(M)])
            for a, b in inner:
                Z[b, 0] = _tuned_clone(ridge).fit(X[a], r[a]).predict(X[b])
                Z[b, 1] = _tuned_clone(forest).fit(N[a], r[a]).predict(N[b])
        else:  # 티어 → 주전 (Lec3 p40–41 ClassifierChain). 실제 티어가 아니라 교차검증한 예측 확률을 넘긴다
            t = make_labels(tr, [tr], "tier")[0]
            X, V = matrix(fs, kind)
            est = make_model("softmax", inner, "tier").fit(X, t)
            Z, W = np.empty((len(t), 3)), np.log(est.predict_proba(V))
            for a, b in inner:
                Z[b] = np.log(_tuned(est).fit(X[a], t[a]).predict_proba(X[b]))
            if base == "chain":
                Z, W = np.hstack([X, Z]), np.hstack([V, W])
        sc = StandardScaler().fit(Z)
        blend = make_model("softmax", inner, task).fit(sc.transform(Z), y)
        return sc.transform(Z), sc.transform(W), blend

    def predict(fs, kind):
        base = kind.removesuffix("+c")
        if base == "vote":  # 확률 평균 (Lec7 p8–12)
            return np.mean([fit(fs, m)[1] for m in members(kind, VOTE_MEMBERS)], axis=0)
        if base == "vote_tuned":  # 등급별 배수를 학습 폴드의 교차검증 점수로 고른다
            m = members(kind, ["vote"])[0]
            s = predict(fs, m) * best_class_weights(y, oof(fs, m))
            return s / s.sum(axis=1, keepdims=True)
        if base == "vote_rank":  # 분류 앙상블과 순위 회귀의 평균
            return np.mean([predict(fs, m) for m in members(kind, ["vote", "rank"])], axis=0)
        if base in SECOND_STAGE:
            _, W, blend = second_stage(fs, kind)
            return blend.predict_proba(W)
        return fit(fs, kind)[1]

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fs, kind in specs:
            name = f"{fs} | {kind}"
            if fs == "prior":            # 최빈 클래스 (과제 2에서는 양성 비율)
                out[name] = np.tile(np.bincount(y) / len(y), (len(va), 1))
            elif fs == "actual_tier":    # 진단용: 실제 티어를 알 때의 주전 비율. 예측 모델이 아니다
                rate = pd.Series(y).groupby(tr["draft_tier"].to_numpy()).mean()
                p = va["draft_tier"].map(rate).to_numpy(float)
                out[name] = np.column_stack([1 - p, p])
            else:
                out[name] = predict(fs, kind)
        inner_oof = {f"{fs} | {kind}": (y, oof(fs, kind)) for fs, kind in oof_for}
    return out, inner_oof


def _fold_metrics(task: str, y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    prob = s if np.allclose(s.sum(axis=1), 1) and (s >= 0).all() else None
    loss = float(log_loss(y, np.clip(prob, 1e-6, 1), labels=range(s.shape[1]))) if prob is not None else np.nan
    if task == "tier":
        p = s.argmax(axis=1)
        return {"macro_f1": f1_score(y, p, average="macro", zero_division=0), "accuracy": accuracy_score(y, p),
                "two_step_error": float(np.mean(np.abs(y - p) == 2)), "log_loss": loss}
    return {"ap": average_precision_score(y, s[:, 1]), "roc_auc": roc_auc_score(y, s[:, 1]), "log_loss": loss}


def run_cv(df, trials, task: str, specs: list[tuple[str, str]], folds: list | None = None, n_jobs: int = -1) -> dict[str, dict]:
    """specs = [(피처 세트, 모델), ...]를 같은 폴드로 평가해 폴드별 점수와 폴드 밖 점수를 반환한다."""
    folds = folds if folds is not None else make_folds(df)

    def one(a, b):
        tr, va = df.iloc[a], df.iloc[b]
        return make_labels(tr, [va], task)[0], _fit_predict(tr, va, trials, task, specs)[0]

    parts = Parallel(n_jobs=n_jobs)(delayed(one)(a, b) for a, b in folds)
    res = {}
    for name in parts[0][1]:
        m = pd.DataFrame([_fold_metrics(task, y, s[name]) for y, s in parts])
        res[name] = {f"{c}_folds": m[c].to_numpy(float) for c in m}
        res[name]["oof"] = [(b, y, s[name]) for (_, b), (y, s) in zip(folds, parts)]
    return res


# =====================================================================
# [단계: 비교 판정] 기준 모델과의 짝지은 차이
# =====================================================================
def summarize(res: dict[str, dict], task: str, baseline: str | None = None, **extra) -> pd.DataFrame:
    """평균 점수와, 대표 지표에서 기준 모델과의 짝지은 비교(보정 SE·승수·판정) 표."""
    baseline, metric = baseline or BASELINE[task], f"{METRIC[task]}_folds"
    paired = _delta_columns(res, baseline, metric) if baseline in res else {}
    rows = []
    for name, r in res.items():
        fs, _, model = name.partition(" | ")
        rows.append({**extra, "task": task, "feature_set": fs, "model": model,
                     **{m: round(float(r[f"{m}_folds"].mean()), 4) for m in METRICS[task]},
                     "score_std": round(float(r[metric].std()), 4), **paired.get(name, {})})
    return pd.DataFrame(rows)


def choose_final(tab: pd.DataFrame, task: str) -> str:
    """기준 모델보다 '우위'인 후보 중 대표 지표가 가장 높은 것. NGS를 쓴 세트와 진단용 행은 후보에서 뺀다."""
    ok = tab[(tab["verdict"] == "우위") & ~tab["feature_set"].str.contains("NGS") & ~tab["feature_set"].isin(["prior", "actual_tier"])]
    if ok.empty:
        return BASELINE[task]
    best = ok.loc[ok[METRIC[task]].idxmax()]
    return f"{best['feature_set']} | {best['model']}"


def _split(name: str) -> tuple[str, str]:
    fs, _, model = name.partition(" | ")
    return fs, model


# =====================================================================
# [단계: 실험 A] 모델 사다리 × 특징 집합
# =====================================================================
def exp_ladder(df, trials) -> tuple[pd.DataFrame, dict]:
    """계획서의 FS-A/B/C/D와 나이·학교를 더한 A+·C+에서 모델 전부를 같은 폴드로 비교한다."""
    tabs, results = [], {}
    for task in METRIC:
        specs = [("prior", "-")] + ([("actual_tier", "-")] if task == "starter" else [])
        specs += [(fs, m) for fs in PLAN_SETS + META_SETS for m in LADDER[task]]
        results[task] = run_cv(df, trials, task, specs)
        tabs.append(summarize(results[task], task))
    return pd.concat(tabs, ignore_index=True), results


def paired_table(res: dict, task: str, pairs: list[tuple[str, str, str]]) -> pd.DataFrame:
    """(설명, 앞, 뒤) 쌍마다 같은 폴드의 점수 차이."""
    metric, rows = f"{METRIC[task]}_folds", []
    for label, a, b in pairs:
        rows.append({"task": task, "comparison": label, "from": a, "to": b,
                     "score_from": round(float(res[a][metric].mean()), 4), "score_to": round(float(res[b][metric].mean()), 4),
                     **_delta_columns({a: res[a], b: res[b]}, a, metric)[b]})
    return pd.DataFrame(rows)


def exp_comparisons(res: dict[str, dict]) -> pd.DataFrame:
    """계획서의 질문별 비교: 트래킹 증분(A→C), 나이·학교, NGS, OvR 대 OvO, 앙상블."""
    tabs = []
    for task, r in res.items():
        single = [m for m in LADDER[task] if m not in ("vote", "stack", "chain", "tier_prob")]
        pairs = [("트래킹 추가 (A → C)", f"FS-Trad | {m}", f"FS-Combo | {m}") for m in single]
        pairs += [("트래킹 추가 (나이·학교 있음)", f"Trad+Meta | {m}", f"FS-Combo+Meta | {m}") for m in single]
        pairs += [("나이·학교 추가", f"FS-Trad | {m}", f"Trad+Meta | {m}") for m in single]
        pairs += [("NGS 추가 (C → D)", f"FS-Combo | {m}", f"FS-Combo+NGS | {m}") for m in single]
        if task == "tier":
            pairs += [("OvR → OvO", f"{fs} | svm{k}_ovr", f"{fs} | svm{k}_ovo") for fs in ("FS-Trad", "Trad+Meta") for k in ("lin", "rbf")]
        pairs += [("앙상블 (Softmax → )", "Trad+Meta | softmax", f"Trad+Meta | {m}") for m in ("vote", "stack")]
        pairs += [("단순한 모델 → FS-C soft voting", "Trad+Meta | softmax", "FS-Combo+Meta | vote")]
        if task == "starter":
            pairs += [("티어 → 주전 사슬", "Trad+Meta | softmax", f"Trad+Meta | {m}") for m in ("chain", "tier_prob")]
        tabs.append(paired_table(r, task, pairs))
    tab = pd.concat(tabs, ignore_index=True)
    tab["q_value"] = _bh_q(tab["p_value"])
    return tab


# =====================================================================
# [단계: 실험 B] 특징 블록 · 전처리
# =====================================================================
def exp_blocks(df, trials) -> pd.DataFrame:
    """FS-A + Softmax에 블록을 하나씩 더한다."""
    specs = [(fs, "softmax") for fs in ["FS-Trad"] + BLOCK_SETS]
    return pd.concat([summarize(run_cv(df, trials, t, specs), t) for t in METRIC], ignore_index=True)


def exp_preprocessing(df, trials) -> pd.DataFrame:
    """군집 특징·PCA·클래스 가중치가 성능을 바꾸는가 (Lec8 p14, Lec9 p29–31). k와 축 수는 안쪽 CV로 고른다."""
    tabs = []
    for t in METRIC:
        for fs in ("FS-Trad", "Trad+Meta"):
            res = run_cv(df, trials, t, [(fs, m) for m in ("softmax", "softmax_kmeans", "softmax_pca", "softmax_nw")])
            tabs.append(summarize(res, t, baseline=f"{fs} | softmax"))
    return pd.concat(tabs, ignore_index=True)


NONLINEAR_SETS = ["FS-Mini", "Trad+Meta", "FS-Core", "FS-Combo+Meta"]
NONLINEAR = [  # (모델, 설명, 강의 근거, 그림 라벨, 과제)
    ("softmax", "Softmax (비교 기준)", "Lec4 p64–69", "Softmax (straight boundary)", "both"),
    ("softmax_l1", "ℓ1 Softmax (특징 자동 선택)", "Lec4 p50·p64", "Softmax, L1 (picks features)", "both"),
    ("ordinal", "등급을 이진 문제 2개로 분해", "Lec3 p27–30", "Ordinal: two yes/no steps", "tier"),
    ("softmax_rbfsim", "RBF 유사도 특징 + Softmax", "Lec5 p18–20", "RBF similarity + Softmax", "both"),
    ("svmrbf_ovo", "SVM (RBF)", "Lec5 p18–22", "SVM, RBF kernel", "both"),
    ("svmpoly_ovo", "SVM (다항 커널)", "Lec5 p16–17", "SVM, polynomial kernel", "both"),
    ("rf", "랜덤포레스트", "Lec7 p26–27", "Random Forest", "both"),
    ("gb", "부스팅", "Lec7 p39–46", "Gradient Boosting", "both"),
    ("vote", "soft voting", "Lec7 p12", "Soft voting", "both"),
    ("vote_tuned", "soft voting + 등급별 임계값", "Lec3 p20–22", "Soft voting + tuned thresholds", "tier"),
    ("rank", "등급 대신 순위를 회귀", "Lec4·Lec7 회귀 + Lec7 p47–51", "Regress the rank, then classify", "both"),
    ("vote_rank", "soft voting과 순위 회귀의 평균", "Lec7 p12", "Soft voting + rank regression", "both"),
]


def _nonlinear_specs(fs: str, task: str) -> list[tuple[str, str]]:
    return [(fs, m + c) for c in ("", "+c") for m, *_, use in NONLINEAR if use in ("both", task)]


def exp_nonlinear(df, trials) -> tuple[pd.DataFrame, dict]:
    """강의의 비선형 분류·임계값·순위 회귀가 Softmax보다 나은가. `+c`는 X에서 포지션 차이를 뺀 판이다.

    비교 기준은 **같은 특징 집합의 Softmax**다. FS-Mini의 특징 4개는 Stage 6의 중요도를 본 뒤에 정했다.
    """
    info, tabs, results = pd.DataFrame([m[:3] for m in NONLINEAR], columns=["base", "what", "lecture"]), [], {}
    for t in METRIC:
        results[t] = {}
        for fs in NONLINEAR_SETS:
            res = run_cv(df, trials, t, _nonlinear_specs(fs, t))
            results[t].update(res)
            tabs.append(summarize(res, t, baseline=f"{fs} | softmax"))
    tab = pd.concat(tabs, ignore_index=True)
    tab["base"], tab["centered"] = tab["model"].str.removesuffix("+c"), tab["model"].str.endswith("+c")
    return tab.merge(info, on="base", how="left").drop(columns="base"), results


RANK_PAIRS = {"tier": ["Trad+Meta", "FS-Combo+Meta"], "starter": ["FS-Core", "FS-Combo+Meta"]}


def exp_rank_repeats(df, trials, seeds=(config.SEED, 2026, 7)) -> pd.DataFrame:
    """가장 나았던 순위 회귀 결합(vote_rank)이 폴드를 다르게 나눠도 soft voting보다 나은가."""
    tabs = []
    for t, sets in RANK_PAIRS.items():
        for seed in seeds:
            res = run_cv(df, trials, t, [(fs, m) for fs in sets for m in ("softmax", "vote", "rank", "vote_rank")], folds=make_folds(df, seed))
            tabs.append(paired_table(res, t, [(b, f"{fs} | {a}", f"{fs} | vote_rank") for fs in sets
                                              for a, b in (("vote", "soft voting → 결합"), ("softmax", "Softmax → 결합"))]).assign(fold_seed=seed))
    return pd.concat(tabs, ignore_index=True)


def selection_corrected(res: dict, task: str, pool: str) -> dict:
    """여러 후보 중 1등을 고른 탓에 부풀려진 만큼을 뺀 점수.

    같은 반복의 나머지 네 폴드에서 1등을 고르고 남은 폴드에서 채점한다. 고르는 데 쓴 폴드와 채점하는 폴드가 다르다.
    """
    names = [k for k in res if "NGS" not in k and not k.startswith(("prior", "actual_tier"))]
    v = np.array([res[k][f"{METRIC[task]}_folds"] for k in names])
    rep = np.arange(v.shape[1]) // config.CV_N_SPLITS
    picked = []
    for f in range(v.shape[1]):
        rest = (rep == rep[f]) & (np.arange(v.shape[1]) != f)
        picked.append(v[v[:, rest].mean(axis=1).argmax(), f])
    best = int(v.mean(axis=1).argmax())
    return {"task": task, "pool": pool, "n_candidates": len(names), "best_model": names[best],
            "best_score": round(float(v[best].mean()), 4), "corrected_score": round(float(np.mean(picked)), 4)}


def exp_repeats(df, trials, finals: dict[str, str], seeds=(2026, 7)) -> pd.DataFrame:
    """폴드를 다르게 나눠도 결론이 같은가. 같은 선수들이므로 폴드 운만 확인하는 검사다."""
    tabs = []
    for t, f in finals.items():
        specs = list(dict.fromkeys([_split(BASELINE[t]), ("Trad+Meta", "softmax"), _split(f), ("FS-Combo+Meta", _split(f)[1]), ("Trad+Meta", _split(f)[1])]))
        for seed in (config.SEED, *seeds):
            tabs.append(summarize(run_cv(df, trials, t, specs, folds=make_folds(df, seed)), t, fold_seed=seed))
    return pd.concat(tabs, ignore_index=True)


# =====================================================================
# [단계: 임계값] 주전 예측을 실제로 쓸 때 (Lec3 p20–24)
# =====================================================================
def pick_threshold(y: np.ndarray, s: np.ndarray, scenario: str, level: float = 0.8) -> float:
    """precision: 정밀도가 level 이상인 임계값 중 재현율이 가장 높은 것. recall: 재현율 level을 지키는 가장 높은 임계값."""
    prec, rec, thr = precision_recall_curve(y, s)
    prec, rec = prec[:-1], rec[:-1]
    if scenario == "recall":
        return float(thr[rec >= level].max())
    ok = (prec >= level) & (np.arange(len(thr)) <= len(thr) - 5)  # 최소 5명은 뽑히는 지점만
    return float(thr[ok][np.argmax(rec[ok])]) if ok.any() else float(thr[-5])


def exp_threshold(df, trials, models: list[str]) -> pd.DataFrame:
    """임계값을 학습 폴드의 교차검증 점수로 고른 뒤 검증 폴드에 적용했을 때의 정밀도와 재현율."""
    specs, folds = [_split(m) for m in models], make_folds(df)

    def one(a, b):
        tr, va = df.iloc[a], df.iloc[b]
        y_va = make_labels(tr, [va], "starter")[0]
        out, inner = _fit_predict(tr, va, trials, "starter", specs, oof_for=tuple(specs))
        rows = []
        for m in models:
            (y_tr, s_tr), s_va = inner[m], out[m][:, 1]
            for name, t in (("정밀도 80% 목표", pick_threshold(y_tr, s_tr[:, 1], "precision")),
                            ("재현율 80% 목표", pick_threshold(y_tr, s_tr[:, 1], "recall")), ("기본값 0.5", 0.5)):
                hit = s_va >= t
                rows.append((m, name, t, int(hit.sum()), int((hit & (y_va == 1)).sum()), int(y_va.sum()), len(y_va)))
        return rows

    d = pd.DataFrame([r for p in Parallel(n_jobs=-1)(delayed(one)(a, b) for a, b in folds) for r in p],
                     columns=["model", "scenario", "threshold", "n_picked", "n_hit", "n_starter", "n"])
    g = d.groupby(["model", "scenario"], sort=False).agg(
        threshold_mean=("threshold", "mean"), threshold_std=("threshold", "std"), n_picked=("n_picked", "sum"),
        n_hit=("n_hit", "sum"), n_starter=("n_starter", "sum"), n=("n", "sum")).reset_index()
    g["precision"], g["recall"], g["share_picked"] = g["n_hit"] / g["n_picked"], g["n_hit"] / g["n_starter"], g["n_picked"] / g["n"]
    return g.drop(columns=["n_picked", "n_hit", "n_starter", "n"]).round(3)


# =====================================================================
# [단계: 진단] 선수별 예측 · 혼동행렬 · 포지션별 · 학습곡선
# =====================================================================
def mean_oof(res_one: dict, df: pd.DataFrame, task: str) -> pd.DataFrame:
    """반복 5회의 폴드 밖 점수를 선수별로 평균한다. 주전 라벨이 폴드마다 다르면 다수결로 정한다."""
    cols = [f"p_{c}" for c in (TIERS if task == "tier" else ("bench", "starter"))]
    o = pd.concat([pd.DataFrame(s, columns=cols).assign(idx=b, y=y) for b, y, s in res_one["oof"]]).groupby("idx").mean()
    o["y"] = (o["y"] >= 0.5).astype(int) if task == "starter" else o["y"].astype(int)
    o["pred"] = o[cols].to_numpy().argmax(axis=1)
    keep = ["nfl_id", "display_name", "combine_position", "sub_position", "draft_year", "draft_tier", "rookie_snaps_reg", "draft_age", "combine_weight", "forty"]
    return df[keep].join(o)


def confusion_table(oof: pd.DataFrame, model: str) -> pd.DataFrame:
    """행(실제 티어)별로 정규화한 혼동행렬 (Lec3 p33–36)."""
    cm = confusion_matrix(oof["y"], oof["pred"], labels=range(3))
    return pd.DataFrame([{"model": model, "actual": TIERS[i], "predicted": TIERS[j], "n": int(cm[i, j]),
                          "share_of_actual": round(float(cm[i, j] / cm[i].sum()), 3)} for i in range(3) for j in range(3)])


def by_position(oofs: dict[str, pd.DataFrame], task: str, model: str) -> pd.DataFrame:
    rows = []
    for pos, g in oofs[task].groupby("combine_position"):
        row = {"task": task, "model": model, "combine_position": pos, "n": len(g)}
        if task == "tier":
            rows.append({**row, "macro_f1": round(f1_score(g["y"], g["pred"], average="macro"), 3), "accuracy": round(accuracy_score(g["y"], g["pred"]), 3)})
        else:
            rows.append({**row, "positive_rate": round(float(g["y"].mean()), 3), "ap": round(average_precision_score(g["y"], g["p_starter"]), 3),
                         "roc_auc": round(roc_auc_score(g["y"], g["p_starter"]), 3)})
    return pd.DataFrame(rows)


def learning_curve(df, trials, finals: dict[str, str], fracs=(0.3, 0.45, 0.6, 0.8, 1.0)) -> pd.DataFrame:
    """학습 폴드의 일부만 썼을 때 학습 점수와 검증 점수 (Lec4 p40–44)."""
    strat = (df["combine_position"] + df["draft_tier"]).to_numpy()

    def one(task, a, b, frac, seed):
        if frac < 1:
            a, _ = train_test_split(a, train_size=frac, random_state=seed, stratify=strat[a])
        tr, va = df.iloc[a], df.iloc[b]
        y_va, y_tr = make_labels(tr, [va, tr], task)
        specs = list(dict.fromkeys([_split(BASELINE[task]), _split(finals[task])]))
        out, _ = _fit_predict(tr, pd.concat([va, tr]), trials, task, specs)
        n = len(va)
        return [{"task": task, "spec": k, "frac": frac, "n_train": len(tr), "train": _fold_metrics(task, y_tr, s[n:])[METRIC[task]],
                 "validation": _fold_metrics(task, y_va, s[:n])[METRIC[task]]} for k, s in out.items()]

    jobs = [(t, a, b, f, i) for t in METRIC for f in fracs for i, (a, b) in enumerate(make_folds(df)[:10])]
    d = pd.DataFrame([r for p in Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs) for r in p])
    return d.groupby(["task", "spec", "frac"], sort=False).agg(
        n_train=("n_train", "mean"), train=("train", "mean"), validation=("validation", "mean"), validation_std=("validation", "std")).round(4).reset_index()


# =====================================================================
# [단계: 해석] 무엇이 예측을 만드는가
# =====================================================================
IMPORTANCE_BLOCKS = {
    "draft age": ["draft_age"], "power-5 school": ["is_power5"],
    "body size": ["combine_height", "combine_weight", "hand_size", "arm_length", "wing_span"],
    "speed (40, 10 yd)": ["forty", "ten_yd_split"], "jumps": ["vertical", "broad_jump"],
    "agility": ["three_cone", "short_shuttle"], "bench press": ["bench_reps"], "position": ["combine_position"],
}


def importance_blocks(df, trials, finals: dict[str, str], n_rep: int = 10) -> pd.DataFrame:
    """검증 폴드에서 한 블록의 값을 선수끼리 함께 섞었을 때 대표 지표가 얼마나 떨어지는가.

    포지션이 다르면 체격 값의 범위가 달라 섞는 것만으로 이상한 선수가 생기므로 포지션 안에서만 섞는다(포지션 블록만 전체에서 섞음).
    """
    folds = make_folds(df)

    def one(task, spec, k, a, b):
        tr, va = df.iloc[a], df.iloc[b]
        y, rng, frames = make_labels(tr, [va], task)[0], np.random.default_rng(config.SEED + k), [va]
        used = set(FEATURE_SETS[spec[0]]["num"]) | {"combine_position"}
        blocks = {n: [c for c in cols if c in used] for n, cols in IMPORTANCE_BLOCKS.items()}
        blocks = {n: c for n, c in blocks.items() if c}
        pos = va["combine_position"].to_numpy()
        for name, cols in blocks.items():
            for _ in range(n_rep):
                order = np.arange(len(va))
                for g in ([None] if name == "position" else np.unique(pos)):
                    m = np.where(pos == g)[0] if g is not None else order.copy()
                    order[m] = rng.permutation(m)
                w = va.copy()
                w[cols] = va[cols].to_numpy()[order]
                frames.append(w)
        s = _fit_predict(tr, pd.concat(frames), trials, task, [spec])[0][" | ".join(spec)]
        score = [_fold_metrics(task, y, s[i * len(va):(i + 1) * len(va)])[METRIC[task]] for i in range(len(frames))]
        return {n: score[0] - float(np.mean(score[1 + j * n_rep: 1 + (j + 1) * n_rep])) for j, n in enumerate(blocks)}

    rows = []
    for task, f in finals.items():
        d = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one)(task, _split(f), k, a, b) for k, (a, b) in enumerate(folds)))
        se = np.sqrt((1 / len(d) + 1 / (config.CV_N_SPLITS - 1)) * d.var(ddof=1))
        rows.append(pd.DataFrame({"task": task, "model": f, "block": d.columns, "score_drop": d.mean().to_numpy(), "se_corrected": se.to_numpy()}))
    return pd.concat(rows).round(4).sort_values(["task", "score_drop"], ascending=[False, False]).reset_index(drop=True)


PROFILE_COLS = ["draft_age", "is_power5", "combine_height", "combine_weight", "arm_length", "forty", "ten_yd_split", "vertical", "broad_jump",
                "three_cone", "bench_reps", "speed_score", "skill_smax_max", "skill_a_pos_max", "ngs_college_production_score"]


def steal_bust_profile(df: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    """지명 순위와 스냅이 어긋난 선수의 특징: 스틸(4라운드 이후인데 주전)과 벤치(1–3라운드인데 비주전)를 같은 티어의 나머지와 비교한다.

    값은 포지션 평균을 빼고 표준편차로 나눈 Z의 차이다. q값은 표 전체(특징 15개 × 2집단)에 대한 보정값이다.
    """
    from scipy import stats
    z = df[PROFILE_COLS].astype(float)
    g = df["combine_position"]
    z = (z - z.groupby(g).transform("mean")) / z.groupby(g).transform("std")
    late, start, rows = (df["draft_tier"] != "1-3R").to_numpy(), (oof["y"] == 1).to_numpy(), []
    for label, a, b in (("스틸 (4라운드 이후 · 주전)", late & start, late & ~start), ("벤치 (1–3라운드 · 비주전)", ~late & ~start, ~late & start)):
        for c in PROFILE_COLS:
            u, v = z.loc[a, c].dropna(), z.loc[b, c].dropna()
            rows.append({"group": label, "n_group": int(a.sum()), "n_rest_of_tier": int(b.sum()), "feature": c, "n_with_value": len(u),
                         "z_group": round(float(u.mean()), 3), "z_rest_of_tier": round(float(v.mean()), 3), "diff": round(float(u.mean() - v.mean()), 3),
                         "p_value": round(float(stats.ttest_ind(u, v, equal_var=False).pvalue), 4)})
    out = pd.DataFrame(rows)
    out["q_value"] = _bh_q(out["p_value"])
    return out


def largest_errors(oofs: dict[str, pd.DataFrame], n: int = 8) -> pd.DataFrame:
    """개별 오류 (Lec3 p36): 모델이 가장 확신하고 틀린 선수들."""
    t, s, base = oofs["tier"], oofs["starter"], ["display_name", "sub_position", "draft_year", "draft_tier", "rookie_snaps_reg", "draft_age", "combine_weight", "forty"]
    s = s.assign(p_top=t["p_1-3R"], p_udfa=t["p_UDFA"])
    t = t.assign(p_starter=s["p_starter"], p_top=t["p_1-3R"], p_udfa=t["p_UDFA"])
    parts = {
        "티어: 1–3라운드인데 미지명으로 예측": t[t["y"] == 0].nlargest(n, "p_udfa"),
        "티어: 미지명인데 1–3라운드로 예측": t[t["y"] == 2].nlargest(n, "p_top"),
        "스틸: 4라운드 이후 주전인데 확률이 낮음": s[(s["y"] == 1) & (s["draft_tier"] != "1-3R")].nsmallest(n, "p_starter"),
        "벤치: 1–3라운드 비주전인데 확률이 높음": s[(s["y"] == 0) & (s["draft_tier"] == "1-3R")].nlargest(n, "p_starter"),
    }
    return pd.concat([d[base + ["p_top", "p_udfa", "p_starter"]].assign(case=k) for k, d in parts.items()]).round(3)[["case"] + base + ["p_top", "p_udfa", "p_starter"]].reset_index(drop=True)


# =====================================================================
# [단계: 최종 평가] Test 봉인 — 팀이 합의했을 때 한 번만
# =====================================================================
def evaluate_on_test(finals: dict[str, str], n_boot: int = 5000) -> pd.DataFrame:
    """봉인된 Test 102명 최종 평가와 부트스트랩 95% 구간 (Lec2 p66). finals = {과제: 최종 모델 이름}. `final_test.open_test`만 부른다."""
    from src.modeling import final_test

    final_test.require_open()
    master = pd.read_parquet(config.PROCESSED_FILES["master_player_table"])
    tr, te = create_or_load_test_split(master, overwrite=False)
    trials, rows = pd.read_parquet(config.PROCESSED_FILES["combine_trials"]), []
    for task, final in finals.items():
        y, metric = make_labels(tr, [te], task)[0], METRIC[task]
        specs = list(dict.fromkeys([("prior", "-"), _split(BASELINE[task]), _split(final), ("FS-Combo+NGS", "softmax")]))
        pred, _ = _fit_predict(tr, te, trials, task, specs)
        rng = np.random.default_rng(config.SEED)
        boots = [i for i in (rng.integers(0, len(te), len(te)) for _ in range(n_boot)) if len(np.unique(y[i])) == len(np.unique(y))]
        score = {k: np.array([_fold_metrics(task, y[i], s[i])[metric] for i in boots]) for k, s in pred.items()}
        for k, s in pred.items():
            lo, hi = np.percentile(score[k], [2.5, 97.5])
            d = np.percentile(score[final] - score[k], [2.5, 97.5])
            rows.append({"task": task, "model": k, "n_test": len(te), **{m: round(v, 4) for m, v in _fold_metrics(task, y, s).items()},
                         "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "final_minus_this_ci": "-" if k == final else f"[{d[0]:.3f}, {d[1]:.3f}]"})
    return pd.DataFrame(rows)


# =====================================================================
# [단계: 그림] 보고서용 그림 (영문 라벨)
# =====================================================================
_TASK_EN = {"tier": "Draft tier (3 classes)", "starter": "Rookie starter (yes / no)"}
_METRIC_EN = {"tier": "macro-F1", "starter": "average precision"}


def _save(fig, name: str, save: bool):
    if save:
        fig.savefig(config.fig_path(7, name), dpi=config.FIG_DPI)
    return fig


def _spec_label(name: str) -> str:
    fs, m = _split(name)
    return f"{SET_LABELS.get(fs, fs)}, {MODEL_LABELS.get(m, m)}"


def plot_ladder(tab: pd.DataFrame, save: bool = True):
    """과제(행) × 특징 집합(열)의 모델 사다리. 가로선은 기준 모델과의 차이의 보정 표준오차."""
    plt = _plt()
    sets = ["FS-Trad", "FS-Track", "FS-Combo", "Trad+Meta", "FS-Combo+Meta", "FS-Combo+NGS"]
    fig, axes = plt.subplots(2, len(sets), figsize=(14, 7), sharex="row", sharey="row", gridspec_kw={"height_ratios": [len(LADDER["tier"]), len(LADDER["starter"])]})
    for row, task in zip(axes, METRIC):
        d = tab[tab["task"] == task].set_index(["feature_set", "model"])
        score = METRIC[task]
        base, prior = d.loc[_split(BASELINE[task]), score], d.loc[("prior", "-"), score]
        for ax, fs in zip(row, sets):
            for y, m in enumerate(LADDER[task]):
                r = d.loc[(fs, m)]
                win = r["verdict"] == "우위"
                ax.errorbar(r[score], y, xerr=r["delta_se_corrected"], fmt="o", ms=6, color=_BLUE, mfc=_BLUE if win else "white", elinewidth=1.2)
            ax.axvline(base, color=_INK, lw=1)
            ax.axvline(prior, color=_ORANGE, lw=1.4, ls="--")
            ax.set_title(SET_LABELS[fs], fontsize=9, color=_INK, loc="left")
            ax.set_yticks(range(len(LADDER[task])), [MODEL_LABELS[m] for m in LADDER[task]])
            _clean(ax)
        row[0].set_ylabel(_TASK_EN[task], fontsize=10, color=_INK)
        row[0].invert_yaxis()
        row[0].set_xlabel(_METRIC_EN[task], fontsize=8, color=_MUTED)
    h = [plt.Line2D([], [], color=_INK, lw=1), plt.Line2D([], [], color=_ORANGE, lw=1.4, ls="--"),
         plt.Line2D([], [], color=_BLUE, marker="o", ls=""), plt.Line2D([], [], color=_BLUE, marker="o", mfc="white", ls="")]
    fig.legend(h, ["baseline: FS-A, Softmax", "no features", "better than baseline by more than 2 SE", "not distinguishable from baseline"],
               loc="upper center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, "model_ladder", save)


def plot_nonlinear(tab: pd.DataFrame, save: bool = True):
    """비선형·순위 회귀 실험의 점수. 세로선은 같은 특징 집합의 Softmax, 가로선은 그 차이의 보정 표준오차 2배."""
    plt = _plt()
    head = {"FS-Mini": "4 features", "Trad+Meta": "FS-A + age, school", "FS-Core": "same + 5 tracking", "FS-Combo+Meta": "FS-C + age, school"}
    rows = {t: [m for m in NONLINEAR if m[4] in ("both", t) and m[0] != "softmax"] for t in METRIC}
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 7), sharex="row", sharey="row", gridspec_kw={"height_ratios": [len(rows[t]) for t in METRIC]})
    for row, t in zip(axes, METRIC):
        for ax, fs in zip(row, NONLINEAR_SETS):
            d = tab[(tab["task"] == t) & (tab["feature_set"] == fs)].set_index("model")
            for y, (m, *_) in enumerate(rows[t]):
                r = d.loc[m]
                ax.errorbar(r[METRIC[t]], y, xerr=2 * r["delta_se_corrected"], fmt="o", ms=6, color=_BLUE,
                            mfc=_BLUE if abs(r["delta_mean"]) > 2 * r["delta_se_corrected"] else "white", elinewidth=1.2)
            ax.axvline(d.loc["softmax", METRIC[t]], color=_INK, lw=1)
            ax.set_title(f"{head[fs]}\nSoftmax = {d.loc['softmax', METRIC[t]]:.3f}", fontsize=9, color=_INK, loc="left")
            ax.set_yticks(range(len(rows[t])), [m[3] for m in rows[t]])
            _clean(ax)
        row[0].invert_yaxis()
        row[0].set_ylabel(_TASK_EN[t], fontsize=10, color=_INK)
        row[0].set_xlabel(_METRIC_EN[t], fontsize=8, color=_MUTED)
    fig.supxlabel("bars: 2 corrected SE of the difference from Softmax on the same features; filled: beyond 2 SE", fontsize=8, color=_MUTED)
    fig.tight_layout(rect=(0, 0.01, 1, 1))
    return _save(fig, "nonlinear", save)


def plot_pr_curve(curves: pd.DataFrame, thresholds: pd.DataFrame, finals: dict[str, str], save: bool = True):
    """주전 예측의 PR 곡선(왼쪽)과 ROC 곡선(오른쪽). 점은 학습 폴드에서 고른 임계값을 검증 폴드에 적용한 결과다."""
    from sklearn.metrics import roc_curve
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    show = [(finals["starter"], _BLUE, "-"), (BASELINE["starter"], _ORANGE, "-"), ("FS-Combo+NGS | vote", _MUTED, "--")]
    for name, color, ls in show:
        d = curves[curves["model"] == name]
        prec, rec, _ = precision_recall_curve(d["y"], d["p"])
        keep = rec[:-1] > 0.02  # 왼쪽 끝은 몇 명으로 요동쳐서 뺀다
        ax.plot(rec[:-1][keep], prec[:-1][keep], color=color, lw=2, ls=ls, label=_spec_label(name))
        fpr, tpr, _ = roc_curve(d["y"], d["p"])
        ax2.plot(fpr, tpr, color=color, lw=2, ls=ls)
    rate = float(curves[curves["model"] == finals["starter"]]["y"].mean())
    ax.axhline(rate, color=_INK, lw=1, ls=":")
    ax.text(1.0, rate - 0.035, "pick at random", ha="right", fontsize=8, color=_INK)
    for (_, r), (text, xy) in zip(thresholds[thresholds["model"] == finals["starter"]].iloc[:2].iterrows(),
                                   (("aiming for 80% precision", (0.12, 0.54)), ("aiming for 80% recall", (0.72, 0.80)))):
        ax.plot(r["recall"], r["precision"], "o", ms=9, color=_INK, zorder=5)
        ax.annotate(f"{text}:\nprecision {r['precision']:.2f}, recall {r['recall']:.2f}", (r["recall"], r["precision"]), xytext=xy, textcoords="data",
                    fontsize=8, color=_INK, va="center", arrowprops=dict(arrowstyle="-", color=_INK, lw=0.8, shrinkB=5))
    ax.set(xlim=(0, 1.02), ylim=(0.2, 1.0))
    ax.set_xlabel("recall: share of actual starters found", fontsize=9, color=_MUTED)
    ax.set_ylabel("precision: share of picks who start", fontsize=9, color=_MUTED)
    ax2.plot([0, 1], [0, 1], color=_INK, lw=1, ls=":")
    ax2.set_xlabel("false positive rate", fontsize=9, color=_MUTED)
    ax2.set_ylabel("true positive rate", fontsize=9, color=_MUTED)
    ax.set_title("Precision-recall", fontsize=10, color=_INK, loc="left")
    ax2.set_title("ROC", fontsize=10, color=_INK, loc="left")
    for a in (ax, ax2):
        _clean(a, "both")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, "pr_curve", save)


def plot_confusion(tab: pd.DataFrame, finals: dict[str, str], save: bool = True):
    """실제 티어별로 정규화한 혼동행렬: 기준 모델, 최종 모델, NGS 벤치마크."""
    plt = _plt()
    models = [BASELINE["tier"], finals["tier"], "FS-Combo+NGS | vote"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", _BLUE])
    for ax, m in zip(axes, models):
        d = tab[tab["model"] == m]
        v = d.pivot(index="actual", columns="predicted", values="share_of_actual").loc[list(TIERS), list(TIERS)].to_numpy()
        n = d.pivot(index="actual", columns="predicted", values="n").loc[list(TIERS), list(TIERS)].to_numpy()
        ax.imshow(v, cmap=cmap, vmin=0, vmax=0.8)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{v[i, j]:.0%}\n{n[i, j]} players", ha="center", va="center", fontsize=9, color="white" if v[i, j] > 0.5 else _INK)
        ax.set_xticks(range(3), TIERS)
        ax.set_yticks(range(3), TIERS)
        ax.set_title(_spec_label(m), fontsize=9, color=_INK, loc="left")
        ax.set_xlabel("predicted tier", fontsize=9, color=_MUTED)
        ax.tick_params(length=0, colors=_MUTED)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("actual tier", fontsize=9, color=_MUTED)
    fig.tight_layout()
    return _save(fig, "confusion", save)


def plot_importance(imp: pd.DataFrame, save: bool = True):
    """블록을 섞었을 때 떨어지는 점수. 가로선은 보정 표준오차."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, task in zip(axes, METRIC):
        d = imp[imp["task"] == task].sort_values("score_drop")
        ax.barh(d["block"], d["score_drop"], xerr=d["se_corrected"], height=0.6, color=_BLUE, error_kw=dict(ecolor=_INK, elinewidth=1))
        ax.axvline(0, color=_MUTED, lw=0.8)
        ax.set_title(_TASK_EN[task], fontsize=10, color=_INK, loc="left")
        ax.set_xlabel(f"drop in {_METRIC_EN[task]} after shuffling", fontsize=8, color=_MUTED)
        _clean(ax)
    fig.tight_layout()
    return _save(fig, "importance", save)


def plot_learning_curve(tab: pd.DataFrame, save: bool = True):
    plt = _plt()
    panels = list(tab[["task", "spec"]].drop_duplicates().itertuples(index=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(12.5, 3.5), sharey=True)
    for ax, (task, spec) in zip(axes, panels):
        d = tab[(tab["task"] == task) & (tab["spec"] == spec)].sort_values("n_train")
        for col, color, name in (("train", _ORANGE, "training score"), ("validation", _BLUE, "validation score")):
            ax.plot(d["n_train"], d[col], color=color, lw=2, marker="o", ms=5, label=name)
        ax.set_title(f"{_TASK_EN[task]}\n{_spec_label(spec)}", fontsize=9, color=_INK, loc="left")
        ax.set_ylabel(_METRIC_EN[task], fontsize=8, color=_MUTED)
        ax.set_ylim(0.2, 1.02)
        _clean(ax, "y")
    fig.supxlabel("number of training players", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    return _save(fig, "learning_curve", save)


def plot_steal_bust(tab: pd.DataFrame, save: bool = True):
    """스틸·벤치 선수가 같은 티어의 나머지와 얼마나 다른가 (포지션 안에서 표준화한 차이)."""
    plt = _plt()
    groups = list(tab["group"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, sharex=True)
    titles = ("Drafted round 4+ or undrafted, but starts\n(compared with same-tier non-starters)", "Drafted rounds 1-3, but does not start\n(compared with same-tier starters)")
    for ax, g, title in zip(axes, groups, titles):
        d = tab[tab["group"] == g].iloc[::-1]
        sig = (d["q_value"] < 0.05).to_numpy()
        ax.barh(d["feature"], d["diff"], height=0.6, color=[_BLUE if s else "#b9c4d0" for s in sig])
        ax.axvline(0, color=_INK, lw=0.8)
        ax.set_title(f"{title}, n = {int(d['n_group'].iloc[0])}", fontsize=9, color=_INK, loc="left")
        _clean(ax)
    fig.supxlabel("difference in within-position Z-score (blue: q < 0.05)", fontsize=8, color=_MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return _save(fig, "steal_bust", save)


# =====================================================================
# [단계: 저장] Stage 7 전체 실행
# =====================================================================
TABLE_NAMES = (
    "model_ladder", "comparisons", "feature_blocks", "preprocessing", "repeats", "threshold", "learning_curve", "importance",
    "nonlinear", "rank_repeats", "selection", "confusion", "by_position", "steal_bust_profile", "largest_errors", "oof_predictions", "curves", "final_models",
)


def run_stage7(save: bool = True) -> dict[str, pd.DataFrame]:
    """Stage 7 전체 실행과 표·그림 저장. Test는 쓰지 않는다. (맥북 기준 약 50~70분)"""
    config.ensure_dirs()
    df, trials = load_inputs()
    print(f"[확인된 결과] Stage 7 표본: Train {len(df)}명, 티어 {df['draft_tier'].value_counts().to_dict()} | Test 봉인")
    out = {}
    out["model_ladder"], res = exp_ladder(df, trials)
    finals = {t: choose_final(out["model_ladder"][out["model_ladder"]["task"] == t], t) for t in METRIC}
    for t, f in finals.items():
        r = res[t][f][f"{METRIC[t]}_folds"].mean()
        print(f"[확인된 결과] {t}: {METRIC[t]} {res[t][BASELINE[t]][f'{METRIC[t]}_folds'].mean():.3f} -> {r:.3f}, 최종 모델 {f}")
    out["final_models"] = pd.DataFrame([{"task": t, "final_model": f} for t, f in finals.items()])
    out["comparisons"] = exp_comparisons(res)
    out["feature_blocks"], out["preprocessing"] = exp_blocks(df, trials), exp_preprocessing(df, trials)
    out["repeats"] = exp_repeats(df, trials, finals)
    out["nonlinear"], res_n = exp_nonlinear(df, trials)
    out["rank_repeats"] = exp_rank_repeats(df, trials)
    out["selection"] = pd.DataFrame([selection_corrected(r[t], t, p) for t in METRIC for p, r in (("모델 사다리", res), ("비선형 실험", res_n))])
    out["threshold"] = exp_threshold(df, trials, list(dict.fromkeys([finals["starter"], BASELINE["starter"]])))
    out["learning_curve"] = learning_curve(df, trials, finals)
    out["importance"] = importance_blocks(df, trials, finals)

    shown = {t: list(dict.fromkeys([BASELINE[t], finals[t], "FS-Combo+NGS | vote"])) for t in METRIC}
    out["confusion"] = pd.concat([confusion_table(mean_oof(res["tier"][m], df, "tier"), m) for m in shown["tier"]], ignore_index=True)
    out["curves"] = pd.concat([pd.DataFrame({"model": m, "y": y, "p": s[:, 1].round(5)}) for m in shown["starter"] for _, y, s in res["starter"][m]["oof"]], ignore_index=True)
    oofs = {t: mean_oof(res[t][finals[t]], df, t) for t in METRIC}
    out["by_position"] = pd.concat([by_position(oofs, t, finals[t]) for t in METRIC], ignore_index=True)
    out["steal_bust_profile"] = steal_bust_profile(df, oofs["starter"])
    out["largest_errors"] = largest_errors(oofs)
    out["oof_predictions"] = pd.concat([d.round(4).assign(task=t) for t, d in oofs.items()], ignore_index=True)
    if save:
        for name in TABLE_NAMES:
            out[name].to_csv(config.TABLES_DIR / f"7_{name}.csv", index=False)
        plot_all(out, save=True)
        print(f"[확인된 결과] Stage 7 표 {len(TABLE_NAMES)}종 · 그림 7종 저장 -> reports/")
    return out


def plot_all(out: dict[str, pd.DataFrame], save: bool = False):
    finals = dict(out["final_models"][["task", "final_model"]].to_numpy())
    plot_ladder(out["model_ladder"], save=save)
    plot_nonlinear(out["nonlinear"], save=save)
    plot_confusion(out["confusion"], finals, save=save)
    plot_pr_curve(out["curves"], out["threshold"], finals, save=save)
    plot_importance(out["importance"], save=save)
    plot_steal_bust(out["steal_bust_profile"], save=save)
    plot_learning_curve(out["learning_curve"], save=save)


def load_or_run(force: bool = False) -> dict[str, pd.DataFrame]:
    """저장된 7_*.csv가 모두 있으면 읽고, 없거나 force=True면 전체를 다시 실행한다 (노트북용)."""
    paths = {n: config.TABLES_DIR / f"7_{n}.csv" for n in TABLE_NAMES}
    if force or not all(p.exists() for p in paths.values()):
        return run_stage7(save=True)
    print("[안내] 저장된 Stage 7 표를 읽었습니다. 다시 계산하려면 load_or_run(force=True) (약 50~70분)")
    return {n: pd.read_csv(p) for n, p in paths.items()}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_stage7(save=True)
