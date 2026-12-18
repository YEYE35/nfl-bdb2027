"""[컴바인 단독 · 비지도] Stage 5 — 포지션 안 운동능력 아키타입 (Lec8 차원 축소 · Lec9 군집).

입력: Stage 4 `master_player_table`(Train 분할만 학습) + Stage 2 `combine_trials` / `combine_forty_curves`
산출:
- reports/tables/5_*.csv, reports/figures/5_*.png : FPCA·k 선택·아키타입 해석

여기서 포지션 안을 둘로 나눈 유형이 11번부터 쓰는 아키타입이다(`within_position_types`, eda.md 6.13). Stage 6·7의 군집 특징
실험(`ArchetypeFeaturizer`)에도 같은 모델을 쓴다. 2026-12-18에 뒤 단계에서 쓰지 않는 DBSCAN, 2차원 임베딩 4종,
이상치 보고(Isolation Forest · GMM · LOF), 라벨 저장을 뺐다.

절대 규칙:
- 모든 비지도 모델(표준화·FPCA·K-Means·GMM)은 **Train 선수로만 fit** 한다.
- 군집에 쓰는 피처는 **드래프트 전 컴바인 정보뿐**이다. 드래프트 결과·경기 타깃은 군집이 끝난 뒤
  "해석"(이 유형이 드래프트·경기 결과와 대응되는가)에만 쓴다.
- K-Means는 PCA 없이 **표준화한 11개 피처 공간**에서 바로 돌린다. PCA는 GMM 적합에만 쓴다(`_gmm_pca_space`).
- 포지션마다 체격·속도 분포가 완전히 다르므로(포지션 교란) **모든 분석은 포지션 그룹별로 따로** 한다.

군집 피처에서 일부러 뺀 것:
- three_cone / short_shuttle / bench_reps : Train 결측 47~77% -> 대치값이 군집을 좌우함
- ten_yd_split, tr40_t*yd_mean            : 트래킹 10야드 vs 공식 기록 포지션 내 r=0.56 (계획서 합격선 0.65 미달)
- tr40_late_retention                     : 0.97~1.00 사실상 상수 (트래킹이 40야드에서 끝남)
- comb_any_*                               : 스킬 드릴까지 포함한 전체 드릴의 최댓값이라 skill_*와 정의상 겹침
                                             (같은 값인 선수: 횡가속 94%, 감속 68%, 가속 56%) -> 폭발력·민첩성이 두 번 계산됨
- NGS 점수                                 : 외부 합성 점수라 "해석·비교용"으로만 남김
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from src import config

# =====================================================================
# [데이터: 컴바인 단독] [단계: 군집 피처 정의] 결측 적고 해석 가능한 11개
#   그룹 이름은 그림에서 깨지지 않도록 영문 키를 쓰고, 표에는 한글 이름을 같이 붙인다.
# =====================================================================
ARCHETYPE_FEATURE_GROUPS: dict[str, list[str]] = {
    "body": ["combine_height", "combine_weight", "arm_length", "hand_size"],
    "speed": ["forty", "skill_smax_max"],
    "power": ["vertical", "broad_jump", "skill_a_pos_max"],
    "agility": ["skill_decel_max", "skill_a_lat_max"],
}
GROUP_KO = {"body": "체격", "speed": "스피드", "power": "폭발력", "agility": "민첩성"}
ARCHETYPE_FEATURES: list[str] = [c for cols in ARCHETYPE_FEATURE_GROUPS.values() for c in cols]
# 값이 작을수록 좋은 피처는 해석할 때 부호를 뒤집는다 (40야드: 작을수록 빠름)
FEATURE_SIGN: dict[str, float] = {"forty": -1.0}

POSITIONS = list(config.POSITION_GROUPS)
NAME_THRESHOLD = 0.30  # 그룹 평균 Z가 ±0.3을 넘을 때만 "↑/↓"로 이름에 넣는다


def _signed(values: pd.Series) -> pd.Series:
    """피처별 부호를 맞춰 '클수록 좋은 방향'으로 통일한다."""
    return values * values.index.map(lambda c: FEATURE_SIGN.get(c, 1.0)).to_numpy()


def _group_scores(z_means: pd.Series) -> pd.Series:
    """피처별 평균 Z(부호 보정)를 4개 그룹(체격·스피드·폭발력·민첩성) 평균으로 묶는다."""
    signed = _signed(z_means)
    return pd.Series({
        grp: float(signed.reindex(cols).mean()) for grp, cols in ARCHETYPE_FEATURE_GROUPS.items()
    })


def _name_from_group_scores(g: pd.Series) -> str:
    """그룹 점수로 사람이 읽을 수 있는 아키타입 이름을 만든다 (예: '스피드↑·체격↓')."""
    ups = [GROUP_KO[k] + "↑" for k, v in g.sort_values(ascending=False).items() if v >= NAME_THRESHOLD][:2]
    downs = [GROUP_KO[k] + "↓" for k, v in g.sort_values().items() if v <= -NAME_THRESHOLD][:1]
    parts = ups + downs
    return "·".join(parts) if parts else "평균형"


# =====================================================================
# [데이터: 컴바인+경기 통합(Train)] [단계: 데이터 로딩]
# =====================================================================
def load_stage5_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train(408명), 트라이얼 표, 40야드 곡선 표를 불러온다. Test는 쓰지 않는다."""
    from src.features.preprocessing import create_or_load_test_split

    master = pd.read_parquet(config.PROCESSED_FILES["master_player_table"])
    train_df, _ = create_or_load_test_split(master, overwrite=False)
    trials = pd.read_parquet(config.PROCESSED_FILES["combine_trials"])
    curves = pd.read_parquet(config.PROCESSED_FILES["combine_forty_curves"])
    print(
        f"[확인된 결과] Stage 5 입력: Train {len(train_df)}명 (포지션별 "
        f"{train_df['combine_position'].value_counts().to_dict()}) | 군집 피처 {len(ARCHETYPE_FEATURES)}개"
    )
    return train_df, trials, curves


# =====================================================================
# [단계: 표준화] 포지션별 Train 중앙값 대치 + 포지션별 Train Z-score
# =====================================================================
class PositionwiseStandardizer(BaseEstimator, TransformerMixin):
    """포지션별 Train 중앙값으로 결측을 채우고, 포지션별 Train 평균·표준편차로 Z-score를 만든다.

    포지션별로 따로 표준화하므로 결과는 "같은 포지션 안에서 몇 표준편차 위/아래인가"를 뜻한다.
    """

    def __init__(self, feature_cols: list[str] | None = None, group_col: str = "combine_position"):
        self.feature_cols = feature_cols
        self.group_col = group_col

    def fit(self, df: pd.DataFrame, y=None) -> "PositionwiseStandardizer":
        self.cols_ = list(self.feature_cols or ARCHETYPE_FEATURES)
        self.stats_: dict[str, dict[str, pd.Series]] = {}
        for pos, g in df.groupby(self.group_col):
            vals = g[self.cols_].apply(pd.to_numeric, errors="coerce")
            med = vals.median()
            filled = vals.fillna(med)
            sd = filled.std(ddof=0)
            sd = sd.where(sd > 1e-9, 1.0)
            self.stats_[pos] = {"median": med, "mean": filled.mean(), "std": sd}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(np.nan, index=df.index, columns=self.cols_, dtype=float)
        for pos, idx in df.groupby(self.group_col).groups.items():
            st = self.stats_.get(pos)
            if st is None:
                continue
            vals = df.loc[idx, self.cols_].apply(pd.to_numeric, errors="coerce").fillna(st["median"])
            out.loc[idx, self.cols_] = ((vals - st["mean"]) / st["std"]).to_numpy(dtype=float)
        # 한 포지션에서 컬럼 전체가 비어 있으면 중앙값도 NaN -> 평균(0)으로 둔다
        return out.fillna(0.0)


def _min_cluster_size(n: int) -> int:
    """군집 하나가 가져야 할 최소 인원: max(5명, 포지션 인원의 ARCHETYPE_MIN_CLUSTER_FRAC)."""
    return max(5, int(np.ceil(config.ARCHETYPE_MIN_CLUSTER_FRAC * n)))


def _gmm_pca_space(Z: np.ndarray, var: float = config.GMM_PCA_VAR) -> np.ndarray:
    """GMM 적합에만 쓰는 PCA 공간 (누적 설명분산 var 이상).

    11차원에서 바로 적합하면 포지션당 33~97명으로는 표본이 부족해, 1명짜리 군집의 분산이 하한(reg_covar)까지
    줄어들고 BIC가 그런 가짜 군집을 고른다 (Train 확인: OL k=5, WR k=6). 거리만 쓰는 K-Means에는 쓰지 않는다.
    """
    return PCA(n_components=var, svd_solver="full", random_state=config.SEED).fit_transform(Z)


# =====================================================================
# [단계: 차원 축소] 40야드 속도 곡선 FPCA (Train-fit, 파이프라인 호환)
# =====================================================================
class FortyCurveFPCA(BaseEstimator, TransformerMixin):
    """40야드 속도 곡선(출발 후 5초, 50점)을 Train 선수로만 PCA해 곡선 모양 점수를 붙인다.

    - 선수별 곡선: 잘림·글리치 없는 40야드 시도 중 최고속도가 가장 높은 시도 1개 (tr40_smax_best와 같은 시도).
      곡선 선택은 그 선수 자신의 시도만 보므로 선수 간 정보가 섞이지 않는다.
    - 부호 규칙: 고유곡선 합이 양수가 되도록 뒤집어 "점수가 클수록 그 시점 속도가 높음"으로 읽히게 한다.
    """

    def __init__(
        self,
        curves_df: pd.DataFrame,
        trials_df: pd.DataFrame,
        n_components: int = config.FPCA_N_COMPONENTS,
        prefix: str = "fpca_pc",
    ):
        self.curves_df = curves_df
        self.trials_df = trials_df
        self.n_components = n_components
        self.prefix = prefix

    def _player_curves(self) -> pd.DataFrame:
        if getattr(self, "_curves_cache", None) is not None:
            return self._curves_cache
        key = list(config.TRIAL_KEY)
        tr = self.trials_df
        ok = tr[(tr["drill_type"] == "FORTY_YARD_DASH") & (~tr["flag_truncated"]) & (~tr["flag_glitch"])]
        best = ok.sort_values("s_max", ascending=False).drop_duplicates("nfl_id")[key]
        curve_cols = [c for c in self.curves_df.columns if c.startswith("s_t")]
        cur = best.merge(self.curves_df, on=key, how="left").set_index("nfl_id")[curve_cols]
        self._curves_cache = cur.dropna(how="any")
        return self._curves_cache

    def fit(self, df: pd.DataFrame, y=None) -> "FortyCurveFPCA":
        cur = self._player_curves()
        train_curves = cur.loc[cur.index.intersection(df["nfl_id"])]
        self.n_train_curves_ = len(train_curves)
        self.mean_curve_ = train_curves.mean().to_numpy()
        self.pca_ = PCA(n_components=self.n_components, random_state=config.SEED).fit(train_curves.to_numpy())
        signs = np.sign(self.pca_.components_.sum(axis=1))
        signs[signs == 0] = 1.0
        self.components_ = self.pca_.components_ * signs[:, None]
        self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_
        self.explained_variance_ = self.pca_.explained_variance_
        self.time_grid_ = np.linspace(0.0, config.FORTY_CURVE_SECONDS, config.FORTY_CURVE_POINTS)
        self.feature_names_ = [f"{self.prefix}{i + 1}" for i in range(self.n_components)]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cur = self._player_curves()
        out = df.copy()
        scores = pd.DataFrame(np.nan, index=df.index, columns=self.feature_names_)
        has = df["nfl_id"].isin(cur.index).to_numpy()
        if has.any():
            X = cur.loc[df.loc[has, "nfl_id"]].to_numpy()
            scores.loc[has, :] = (X - self.mean_curve_) @ self.components_.T
        out[self.feature_names_] = scores.to_numpy()
        return out


def fpca_relationships(df_with_fpca: pd.DataFrame, fpca_cols: list[str]) -> pd.DataFrame:
    """FPCA 점수와 40야드·F-V·경기 속도 타깃의 포지션 내 상관 (Train만, 경기 타깃은 저노출 제외)."""
    targets = ["forty", "tr40_fv_vmax", "tr40_fv_tau", "g_smax_top5pct_mean"]
    rows = []
    for pc in fpca_cols:
        row = {"fpca": pc}
        for t in targets:
            d = df_with_fpca[[pc, t, "combine_position", "low_exposure"]].copy()
            if t.startswith("g_"):
                d = d[~d["low_exposure"]]
            d = d.dropna(subset=[pc, t])
            for c in (pc, t):
                d[c] = d[c] - d.groupby("combine_position")[c].transform("mean")
            row[f"r_within_{t}"] = round(float(d[pc].corr(d[t])), 3) if len(d) > 10 else np.nan
            row[f"n_{t}"] = len(d)
        rows.append(row)
    return pd.DataFrame(rows)


# =====================================================================
# [단계: 군집 ①] k 선택 근거 — K-Means(관성·실루엣) / GMM(BIC·AIC) (Lec9)
# =====================================================================
def select_k_table(
    z_df: pd.DataFrame,
    pos_series: pd.Series,
    k_range: tuple[int, ...] = config.ARCHETYPE_K_RANGE,
    cov_types: tuple[str, ...] = ("full", "tied", "diag", "spherical"),
) -> dict[str, pd.DataFrame]:
    """포지션별로 두 군집 방법을 돌려 k 선택 근거 표를 만든다.

    K-Means는 표준화한 11개 피처 공간, GMM은 PCA(80%) 공간(`_gmm_pca_space`)을 쓴다.
    """
    km_rows, gmm_rows, summary = [], [], []
    for pos in POSITIONS:
        Z = z_df[pos_series.to_numpy() == pos].to_numpy()
        if len(Z) < max(k_range) + 2:
            continue
        P_gmm = _gmm_pca_space(Z)

        for k in k_range:
            km = KMeans(n_clusters=k, n_init=20, random_state=config.SEED).fit(Z)
            smallest = int(np.bincount(km.labels_).min())
            km_rows.append({
                "combine_position": pos, "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(Z, km.labels_)), 4),
                "min_cluster_size": smallest,
                "size_ok": smallest >= _min_cluster_size(len(Z)),
            })

        for cov in cov_types:
            for k in range(1, max(k_range) + 1):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gmm = GaussianMixture(
                        n_components=k, covariance_type=cov, n_init=3,
                        reg_covar=1e-4, random_state=config.SEED,
                    ).fit(P_gmm)
                gmm_rows.append({
                    "combine_position": pos, "covariance_type": cov, "k": k,
                    "bic": round(float(gmm.bic(P_gmm)), 2), "aic": round(float(gmm.aic(P_gmm)), 2),
                    "converged": bool(gmm.converged_),
                })

        km_pos = pd.DataFrame([r for r in km_rows if r["combine_position"] == pos])
        g_pos = pd.DataFrame([r for r in gmm_rows if r["combine_position"] == pos])
        ok_pos = km_pos[km_pos["size_ok"]] if km_pos["size_ok"].any() else km_pos[km_pos["k"] == 2]
        best_km = ok_pos.loc[ok_pos["silhouette"].idxmax()]
        best_g = g_pos.loc[g_pos["bic"].idxmin()]
        summary.append({
            "combine_position": pos, "n_players": len(Z), "gmm_n_pc_80": P_gmm.shape[1],
            "min_cluster_size_rule": _min_cluster_size(len(Z)),
            "kmeans_best_k(silhouette)": int(best_km["k"]),
            "kmeans_best_silhouette": float(best_km["silhouette"]),
            "gmm_best_k(BIC)": int(best_g["k"]), "gmm_best_cov": best_g["covariance_type"],
        })
    out = {
        "summary": pd.DataFrame(summary),
        "kmeans": pd.DataFrame(km_rows),
        "gmm": pd.DataFrame(gmm_rows),
    }
    print("[확인된 결과] k 선택 근거 (포지션별 K-Means 실루엣 최적 k / GMM BIC 최적 k):")
    print(out["summary"].to_string(index=False))
    return out


def cluster_stability(X: np.ndarray, k: int, n_boot: int = 50, seed: int = config.SEED) -> tuple[float, float]:
    """부트스트랩으로 다시 학습한 K-Means가 원래 군집과 얼마나 같은지(ARI 평균·표준편차).

    ARI 1.0 = 완전히 같은 군집, 0 = 우연 수준. 소표본 군집이 '진짜 구조'인지 확인하는 용도.
    """
    if n_boot <= 0:
        return float("nan"), float("nan")
    base = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X).labels_
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), size=len(X), replace=True)
        km_b = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1_000_000))).fit(X[idx])
        aris.append(adjusted_rand_score(base, km_b.predict(X)))
    return float(np.mean(aris)), float(np.std(aris))


# =====================================================================
# [단계: 군집 ②] 포지션별 아키타입 모델 (Train-fit / transform)
# =====================================================================
class PositionArchetypeModel(BaseEstimator, TransformerMixin):
    """포지션마다 [표준화 -> K-Means]를 Train으로 학습하고 아키타입 라벨을 붙인다.

    - k: `k_by_position`으로 직접 지정하거나, 없으면 k_range 안에서 실루엣이 가장 높은 k.
      소표본 과적합(예: TE 33명을 6개로 쪼개 1~4명짜리 군집)을 막기 위해 가장 작은 군집이
      max(5명, 인원의 10%) 이상인 k만 후보로 둔다.
    - 라벨 번호는 군집 크기 순서(A1이 가장 큼)로 다시 매겨 실행마다 같은 이름이 나오게 한다.
    """

    def __init__(
        self,
        k_by_position: dict[str, int] | None = None,
        k_range: tuple[int, ...] = config.ARCHETYPE_K_RANGE,
        feature_cols: list[str] | None = None,
        n_boot: int = 50,
    ):
        self.k_by_position = k_by_position
        self.k_range = k_range
        self.feature_cols = feature_cols
        self.n_boot = n_boot

    def _best_k(self, X: np.ndarray) -> int:
        """실루엣이 가장 높은 k. 단, 가장 작은 군집이 최소 인원 규칙을 넘는 k만 후보로 둔다."""
        scores = {}
        for k in self.k_range:
            if k >= len(X):
                continue
            lab = KMeans(n_clusters=k, n_init=20, random_state=config.SEED).fit_predict(X)
            if np.bincount(lab).min() >= _min_cluster_size(len(X)):
                scores[k] = silhouette_score(X, lab)
        return int(max(scores, key=scores.get)) if scores else 2

    def fit(self, df: pd.DataFrame, y=None) -> "PositionArchetypeModel":
        self.scaler_ = PositionwiseStandardizer(self.feature_cols).fit(df)
        Z = self.scaler_.transform(df)
        pos_arr = df["combine_position"].to_numpy()
        self.models_: dict[str, dict] = {}
        prof_rows, grp_rows = [], []
        for pos in POSITIONS:
            m = pos_arr == pos
            if m.sum() < max(self.k_range) + 2:
                continue
            Zp = Z[m]
            X = Zp.to_numpy()
            k = int((self.k_by_position or {}).get(pos) or self._best_k(X))
            km = KMeans(n_clusters=k, n_init=20, random_state=config.SEED).fit(X)
            order = np.argsort(-np.bincount(km.labels_, minlength=k), kind="stable")
            remap = {int(old): new for new, old in enumerate(order)}
            labels = np.array([remap[int(l)] for l in km.labels_])
            ari_mean, ari_std = cluster_stability(X, k, n_boot=self.n_boot)
            self.models_[pos] = {
                "kmeans": km, "remap": remap, "k": k,
                "silhouette": float(silhouette_score(X, labels)),
                "stability_ari": ari_mean, "stability_ari_std": ari_std, "n": int(m.sum()),
            }
            for c in range(k):
                zc = Zp[labels == c].mean()
                g = _group_scores(zc)
                arch = f"{pos}-A{c + 1}"
                name = _name_from_group_scores(g)
                prof_rows.append({"combine_position": pos, "archetype": arch, "n": int((labels == c).sum()), **zc.round(3).to_dict()})
                grp_rows.append({
                    "combine_position": pos, "archetype": arch, "archetype_name": name,
                    "n": int((labels == c).sum()), **{GROUP_KO[k2]: round(v, 3) for k2, v in g.items()},
                })
        self.profiles_ = pd.DataFrame(prof_rows)
        self.group_profiles_ = pd.DataFrame(grp_rows)
        self.name_map_ = dict(zip(self.group_profiles_["archetype"], self.group_profiles_["archetype_name"]))
        self.summary_ = pd.DataFrame([
            {"combine_position": p, "k": v["k"], "n": v["n"],
             "silhouette": round(v["silhouette"], 4),
             "stability_ari": round(v["stability_ari"], 3), "stability_ari_std": round(v["stability_ari_std"], 3)}
            for p, v in self.models_.items()
        ])
        print("[확인된 결과] 아키타입 모델 학습 (Train 전용):")
        print(self.summary_.to_string(index=False))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """아키타입 라벨·이름·군집 중심까지 거리를 반환한다 (index는 df와 같음)."""
        Z = self.scaler_.transform(df)
        out = pd.DataFrame(index=df.index, columns=["archetype", "archetype_name", "archetype_dist"], dtype=object)
        pos_arr = df["combine_position"].to_numpy()
        for pos, mdl in self.models_.items():
            m = pos_arr == pos
            if not m.any():
                continue
            X = Z[m].to_numpy()
            raw = mdl["kmeans"].predict(X)
            lab = np.array([mdl["remap"][int(l)] for l in raw])
            dist = np.min(mdl["kmeans"].transform(X), axis=1)
            archs = [f"{pos}-A{c + 1}" for c in lab]
            out.loc[m, "archetype"] = archs
            out.loc[m, "archetype_name"] = [self.name_map_[a] for a in archs]
            out.loc[m, "archetype_dist"] = dist
        out["archetype_dist"] = out["archetype_dist"].astype(float)
        return out

    def one_hot_columns(self) -> list[str]:
        return [f"arch_{pos}_A{c + 1}" for pos, mdl in self.models_.items() for c in range(mdl["k"])]

    def one_hot(self, df: pd.DataFrame) -> pd.DataFrame:
        """Stage 6·7 '군집 특징 추가' 실험용 원핫 (학습한 포지션×아키타입 열이 항상 같은 순서)."""
        lab = self.transform(df)["archetype"]
        cols = self.one_hot_columns()
        oh = pd.DataFrame(0, index=df.index, columns=cols, dtype=np.int8)
        for i, a in lab.items():
            if isinstance(a, str):
                oh.loc[i, "arch_" + a.replace("-", "_")] = 1
        return oh


class ArchetypeFeaturizer(BaseEstimator, TransformerMixin):
    """Pipeline 안에서 쓰는 래퍼: CV 폴드마다 학습 폴드로 아키타입을 fit하고 원핫 열을 붙인다."""

    def __init__(self, k_by_position: dict[str, int] | None = None, n_boot: int = 0):
        self.k_by_position = k_by_position
        self.n_boot = n_boot

    def fit(self, df: pd.DataFrame, y=None) -> "ArchetypeFeaturizer":
        with _quiet():
            self.model_ = PositionArchetypeModel(k_by_position=self.k_by_position, n_boot=self.n_boot).fit(df)
        self.feature_names_ = self.model_.one_hot_columns()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        oh = self.model_.one_hot(df)
        out[self.feature_names_] = oh.to_numpy()
        return out


class _quiet:
    """print 출력을 잠시 끄는 컨텍스트 (CV 안에서 반복 출력 방지)."""

    def __enter__(self):
        import io
        import sys
        self._stdout = sys.stdout
        sys.stdout = io.StringIO()

    def __exit__(self, *exc):
        import sys
        sys.stdout = self._stdout


# =====================================================================
# [단계: 아키타입 해석] 군집 × 드래프트 티어 · 주전 여부 · 경기 속도 (Train만)
# =====================================================================
K_BY_POSITION = {p: 2 for p in POSITIONS}      # Stage 5에서 실루엣으로 고른 개수 (D66)


def within_position_types(train: pd.DataFrame, pool: np.ndarray, n_boot: int = 0) -> tuple[np.ndarray, np.ndarray, PositionArchetypeModel]:
    """11번부터 쓰는 아키타입. `pool` 선수로만 학습한 유형 라벨과, 같은 인원 비율로 체중만으로 나눈 기준선 라벨 (D71·D73).

    라벨은 "포지션-유형" 꼴이다(예: DL-A1). 앞부분이 포지션이라 묶음 평균을 포지션 쪽으로 당길 때 쓴다(D72).
    """
    with _quiet():
        model = PositionArchetypeModel(K_BY_POSITION, n_boot=n_boot).fit(train.iloc[pool])
        label = model.transform(train)["archetype"].to_numpy(str)
    pos, w = train["combine_position"].to_numpy(), train["combine_weight"].to_numpy(float)
    in_pool = np.zeros(len(train), dtype=bool)
    in_pool[pool] = True
    weight2 = np.empty(len(train), dtype=object)
    for p in POSITIONS:
        m, ref = pos == p, (pos == p) & in_pool
        heavy = pd.Series(w[ref]).groupby(label[ref]).mean().idxmax()
        cut = np.nanquantile(w[ref], 1 - (label[ref] == heavy).mean())
        weight2[m] = np.where(w[m] > cut, f"{p}-무거움", f"{p}-가벼움")
    return label, weight2.astype(str), model


def interpret_archetypes(model: PositionArchetypeModel, train_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """군집이 드래프트·경기 결과와 대응되는지 본다. 결과 변수는 군집 학습에 쓰지 않았다.

    - starter_flag는 Train 기준으로만 만든다 (RelativeTargetEncoder, Train-fit).
    - 경기 속도 타깃은 저노출(20플레이 미만) 선수를 뺀다.
    - 검정: 티어·주전은 카이제곱, 경기 속도는 Kruskal-Wallis. 표본이 작아 p값은 참고용이다.
    """
    from src.features.game_targets import RelativeTargetEncoder

    lab = model.transform(train_df)
    d = train_df[["nfl_id", "combine_position", "draft_tier", "low_exposure", "g_smax_top5pct_mean"]].copy()
    d[["archetype", "archetype_name"]] = lab[["archetype", "archetype_name"]].to_numpy()
    rel = RelativeTargetEncoder().fit(train_df).transform(train_df)
    d["starter_flag"] = rel["starter_flag"].to_numpy()

    rows, tests = [], []
    for pos in model.models_:
        dp = d[d["combine_position"] == pos]
        for arch, g in dp.groupby("archetype"):
            tgt = g.loc[~g["low_exposure"], "g_smax_top5pct_mean"].dropna()
            rows.append({
                "combine_position": pos, "archetype": arch, "archetype_name": model.name_map_[arch],
                "n": len(g),
                "share_1_3R": round(float((g["draft_tier"] == "1-3R").mean()), 3),
                "share_4_7R": round(float((g["draft_tier"] == "4-7R").mean()), 3),
                "share_UDFA": round(float((g["draft_tier"] == "UDFA").mean()), 3),
                "starter_rate": round(float(g["starter_flag"].mean()), 3),
                "n_speed_target": len(tgt),
                "speed_target_mean": round(float(tgt.mean()), 3) if len(tgt) else np.nan,
                "speed_target_median": round(float(tgt.median()), 3) if len(tgt) else np.nan,
            })
        tier_tab = pd.crosstab(dp["archetype"], dp["draft_tier"])
        st_tab = pd.crosstab(dp["archetype"], dp["starter_flag"])
        groups = [g.loc[~g["low_exposure"], "g_smax_top5pct_mean"].dropna().to_numpy() for _, g in dp.groupby("archetype")]
        groups = [g for g in groups if len(g) >= 3]
        tests.append({
            "combine_position": pos,
            "chi2_p_draft_tier": round(float(stats.chi2_contingency(tier_tab)[1]), 4) if tier_tab.shape[0] > 1 and tier_tab.shape[1] > 1 else np.nan,
            "chi2_p_starter": round(float(stats.chi2_contingency(st_tab)[1]), 4) if st_tab.shape[0] > 1 and st_tab.shape[1] > 1 else np.nan,
            "kruskal_p_speed_target": round(float(stats.kruskal(*groups).pvalue), 4) if len(groups) > 1 else np.nan,
        })
    summary, test_tbl = pd.DataFrame(rows), pd.DataFrame(tests)
    print("[확인된 결과] 아키타입 × 결과 대응 검정 (Train, p값은 소표본 참고용):")
    print(test_tbl.to_string(index=False))
    return {"summary": summary, "tests": test_tbl, "player_labels": d}


# =====================================================================
# [단계: 그림] 보고서용 그림 (영문 라벨: 한글 폰트 없는 환경에서도 깨지지 않게)
# =====================================================================
def _plt():
    import matplotlib.pyplot as plt
    return plt


def plot_fpca(fpca: FortyCurveFPCA, save: bool = True):
    """평균 곡선 ± 2·sqrt(고유값)·고유곡선: 각 주성분이 곡선 모양을 어떻게 바꾸는지 보여 준다."""
    plt = _plt()
    t = fpca.time_grid_
    fig, axes = plt.subplots(1, fpca.n_components, figsize=(4 * fpca.n_components, 3.4), sharey=True)
    for i, ax in enumerate(np.atleast_1d(axes)):
        sd = np.sqrt(fpca.explained_variance_[i])
        ax.plot(t, fpca.mean_curve_, color="black", lw=1.2, label="mean")
        ax.plot(t, fpca.mean_curve_ + 2 * sd * fpca.components_[i], color="tab:red", label="+2 sd")
        ax.plot(t, fpca.mean_curve_ - 2 * sd * fpca.components_[i], color="tab:blue", label="-2 sd")
        ax.set_title(f"FPCA PC{i + 1} ({fpca.explained_variance_ratio_[i]:.1%})")
        ax.set_xlabel("seconds after onset")
    np.atleast_1d(axes)[0].set_ylabel("speed (yd/s)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(config.fig_path(5, "fpca_eigencurves"), dpi=config.FIG_DPI)
    return fig


def plot_k_selection(ksel: dict[str, pd.DataFrame], save: bool = True):
    plt = _plt()
    pos_list = list(ksel["summary"]["combine_position"])
    fig, axes = plt.subplots(2, len(pos_list), figsize=(3.2 * len(pos_list), 6))
    for j, pos in enumerate(pos_list):
        km = ksel["kmeans"][ksel["kmeans"]["combine_position"] == pos]
        ax = axes[0, j]
        ax.plot(km["k"], km["inertia"], marker="o", color="tab:gray")
        ax.set_title(pos); ax.set_xlabel("k")
        if j == 0:
            ax.set_ylabel("K-Means inertia")
        ax2 = ax.twinx()
        ax2.plot(km["k"], km["silhouette"], marker="s", color="tab:orange")
        if j == len(pos_list) - 1:
            ax2.set_ylabel("silhouette", color="tab:orange")
        g = ksel["gmm"][ksel["gmm"]["combine_position"] == pos]
        for cov, gc in g.groupby("covariance_type"):
            axes[1, j].plot(gc["k"], gc["bic"], marker=".", label=cov)
        axes[1, j].set_xlabel("k")
        if j == 0:
            axes[1, j].set_ylabel("GMM BIC (lower = better)")
            axes[1, j].legend(fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(config.fig_path(5, "k_selection"), dpi=config.FIG_DPI)
    return fig


def plot_archetype_radar(model: PositionArchetypeModel, save: bool = True):
    """포지션별 아키타입의 4개 그룹 평균 Z(부호 보정)를 레이더 차트로 비교한다."""
    plt = _plt()
    groups = list(ARCHETYPE_FEATURE_GROUPS)
    angles = np.linspace(0, 2 * np.pi, len(groups), endpoint=False).tolist()
    angles += angles[:1]
    pos_list = list(model.models_)
    fig, axes = plt.subplots(1, len(pos_list), figsize=(3.4 * len(pos_list), 3.6), subplot_kw={"polar": True})
    for ax, pos in zip(np.atleast_1d(axes), pos_list):
        gp = model.group_profiles_[model.group_profiles_["combine_position"] == pos]
        for _, r in gp.iterrows():
            vals = [r[GROUP_KO[g]] for g in groups]
            vals += vals[:1]
            ax.plot(angles, vals, lw=1.2, label=f"{r['archetype'].split('-')[-1]} (n={r['n']})")
            ax.fill(angles, vals, alpha=0.08)
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(groups, fontsize=8)
        ax.set_ylim(-1.5, 1.5)
        ax.set_yticks([-1.0, 0.0, 1.0]); ax.set_yticklabels(["-1", "0", "+1"], fontsize=6, color="gray")
        ax.set_rlabel_position(22.5)
        ax.set_title(pos, pad=22, fontsize=11)
        ax.legend(fontsize=6, loc="lower right", bbox_to_anchor=(1.25, -0.15))
    fig.tight_layout()
    if save:
        fig.savefig(config.fig_path(5, "archetype_radar"), dpi=config.FIG_DPI)
    return fig


def run_stage5(save: bool = True, k_by_position: dict[str, int] | None = None) -> dict[str, object]:
    """Stage 5 전체 실행: 표·그림 저장."""
    config.ensure_dirs()
    train_df, trials, curves = load_stage5_inputs()
    pos = train_df["combine_position"]

    Z = PositionwiseStandardizer().fit_transform(train_df)

    fpca = FortyCurveFPCA(curves, trials).fit(train_df)
    tr_f = fpca.transform(train_df)
    fpca_rel = fpca_relationships(tr_f, fpca.feature_names_)
    print(f"[확인된 결과] 40야드 곡선 FPCA: Train 곡선 {fpca.n_train_curves_}개 | 설명분산 "
          f"{np.round(fpca.explained_variance_ratio_, 3).tolist()}")

    ksel = select_k_table(Z, pos)
    model = PositionArchetypeModel(k_by_position=k_by_position).fit(train_df)
    interp = interpret_archetypes(model, train_df)

    out = {
        "fpca_relationships": fpca_rel,
        "k_summary": ksel["summary"], "k_kmeans": ksel["kmeans"], "k_gmm": ksel["gmm"],
        "archetype_summary": model.summary_, "archetype_profiles": model.profiles_,
        "archetype_group_profiles": model.group_profiles_,
        "archetype_outcomes": interp["summary"], "archetype_tests": interp["tests"],
    }
    if save:
        for name, tbl in out.items():
            tbl.to_csv(config.TABLES_DIR / f"5_{name}.csv", index=False)
        plot_fpca(fpca); plot_k_selection(ksel); plot_archetype_radar(model)
        print(f"[확인된 결과] Stage 5 표 {len(out)}종 · 그림 3종 저장 -> reports/")
    out.update({"model": model, "fpca": fpca})
    return out


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_stage5(save=True)
