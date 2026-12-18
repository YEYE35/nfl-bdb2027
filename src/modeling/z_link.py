"""[컴바인+경기 통합] 포지션과 아키타입 중 어디에서 컴바인 → 성과(X → Z)의 연결이 더 잘 보이는가 (Stage 11).

Stage 9의 Z 후보(신뢰도를 통과한 17개)와 Stage 5의 아키타입(포지션 안을 둘로 나눈 유형, eda.md 6.13)을 받아, **같은 선수 · 같은 폴드 · 같은 X · 같은 모델(Ridge)**에서
묶는 방식만 바꿔 비교한다. 기준은 결과를 보기 전에 reports/eda.md 6.7(D28~D32)에 적었다.
결측은 2026-12-18부터 **묶음과 무관하게** 채운다(D48). 묶음별 중앙값으로 채우면 묶는 방식 말고도 X가 달라져서,
아키타입의 우위로 보였던 것의 절반 이상이 거기서 나왔다. 예전 방식은 민감도로 남긴다.

- 연결의 세기(`r2_within`)  : 묶음 평균만 쓴 예측보다 컴바인을 더했을 때 오차가 줄어든 비율
- 두 묶음의 우열(`r2_total`): 묶음 평균 + 컴바인으로 Z를 맞힌 R². 분모가 같아 묶음끼리 바로 비교할 수 있다

절대 준수 규칙:
- Train 선수만 쓴다. 아키타입 · 결측 추정 · 중심 · Ridge는 폴드마다 학습 폴드로 다시 만든다.
- 이 단계에서는 Z를 고르지 않는다. 고르는 일은 다음 단계에서 D13 · D14의 규칙으로 한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (IterativeImputer를 쓰려면 필요)
from sklearn.impute import IterativeImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import RobustScaler

from src import config
from src.features import archetype_groups as ag
from src.features import archetypes as at
from src.features import z_candidates as zc
from src.features.preprocessing import WithinGroupMedianImputer, create_or_load_test_split, get_feature_columns
from src.modeling.regression import _bh_q

X_MAIN = list(ag.GROUP_FEATURES)
X_CORE = [c for c in get_feature_columns("FS-Core")[0] if c not in ("draft_age", "is_power5")]   # 민감도용 17개
X_AGE = ["draft_age"]             # 드래프트 전에 아는 값이지만 컴바인 기록은 아니라 따로 둔다 (D49)
ALPHAS = np.logspace(-2, 4, 25)
SHRINK_K = 10                     # 묶음 평균의 가중치 = n / (n + 10)
N_PERM = 2000
GROUPINGS = {"position": "공식 포지션", "archetype": "아키타입"}      # 아키타입 = 포지션 안을 둘로 나눈 유형 (D71)
REFERENCES = {"sub_position": "세부 포지션 (참고)", "weight2": "포지션 안 체중 묶음 (참고)"}


# =====================================================================
# [데이터: 컴바인+경기 통합] [단계: 데이터 로딩] 앞 단계의 결과 불러오기
# =====================================================================
def load_inputs() -> dict[str, object]:
    """Stage 9의 Z 표와 신뢰도 판정, Stage 5의 아키타입을 불러온다. 저장된 파일이 없으면 다시 만든다."""
    z_path, s_path = config.PROCESSED_DIR / "z_candidates_train.parquet", config.TABLES_DIR / "9_z_candidates.csv"
    if not (z_path.exists() and s_path.exists()):
        zc.run_z_candidates(save=True)
    train, _ = create_or_load_test_split(pd.read_parquet(config.PROCESSED_FILES["master_player_table"]))
    z = pd.read_parquet(z_path).set_index("nfl_id").reindex(train["nfl_id"]).reset_index(drop=True)
    summary = pd.read_csv(s_path)
    passed = summary[summary["status"].str.startswith("통과")].reset_index(drop=True)
    labels = pd.Series(_group_labels(train, np.arange(len(train)), "archetype"), index=train.index, name="archetype")
    saved = config.TABLES_DIR / "5_archetype_group_profiles.csv"
    if saved.exists():
        old = pd.read_csv(saved).set_index("archetype")["n"]
        assert (labels.value_counts().reindex(old.index) == old).all(), "Stage 5에 저장된 유형별 인원과 지금 만든 유형이 다릅니다"
    print(f"[확인된 결과] Train {len(train)}명 | 통과한 Z {len(passed)}개 | 아키타입 {labels.value_counts().sort_index().to_dict()}")
    return {"train": train, "z": z, "passed": passed, "labels": labels}


# =====================================================================
# [단계: 모델] 묶음 평균(수축) + 컴바인 Ridge
# =====================================================================
def _group_center(v: np.ndarray, g: np.ndarray, g_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """묶음 평균을 전체 평균 쪽으로 당긴 값. (학습 선수용, 새 선수용)을 돌려준다. 처음 보는 묶음은 전체 평균을 쓴다.

    이름이 "포지션-유형"이면 전체 평균 대신 **그 포지션의 (당긴) 평균** 쪽으로 당긴다 (D72).
    """
    overall = v.mean(axis=0)
    names, code = np.unique(g, return_inverse=True)
    if any("-" in str(x) for x in names):
        parent = lambda a: np.array([str(x).split("-")[0] for x in a])
        overall = _group_center(v, parent(g), parent(names))[1]
    n = np.bincount(code).astype(float)
    one_hot = np.eye(len(names))[code]
    mean = one_hot.T @ v / n[:, None]
    center = overall + (n / (n + SHRINK_K))[:, None] * (mean - overall)
    table = np.vstack([center, v.mean(axis=0)])
    pos = {name: i for i, name in enumerate(names)}
    return table[code], table[[pos.get(x, len(names)) for x in g_new]]


def _ridge_predict(X: np.ndarray, Y: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    """표준화 + Ridge. 규제 세기는 학습 선수의 LOO 오차로 열(타깃)마다 따로 고른다 (`RidgeCV`와 같은 방법, 여러 타깃을 한 번에)."""
    mx, sx, my = X.mean(axis=0), X.std(axis=0), Y.mean(axis=0)
    sx = np.where(sx > 1e-9, sx, 1.0)
    U, d, Vt = np.linalg.svd((X - mx) / sx, full_matrices=False)
    R = Y - my
    UtY = U.T @ R
    best_err, best_f = np.full(Y.shape[1], np.inf), np.zeros((len(d), Y.shape[1]))
    for a in ALPHAS:
        f = d**2 / (d**2 + a)
        leverage = (U**2) @ f + 1 / len(X)
        err = (((R - U @ (f[:, None] * UtY)) / (1 - leverage)[:, None]) ** 2).mean(axis=0)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_f[:, better] = (d / (d**2 + a))[:, None]
    return my + ((X_new - mx) / sx) @ Vt.T @ (best_f * UtY)


_TYPE_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}      # 같은 학습 선수로 만든 유형은 다시 만들지 않는다


def _group_labels(train: pd.DataFrame, pool: np.ndarray, grouping: str) -> np.ndarray:
    """전체 선수의 묶음 이름. 아키타입은 `pool`(검증 폴드를 뺀 Train 선수)로만 학습한다."""
    if grouping == "none":
        return np.full(len(train), "all")
    if grouping in ("archetype", "weight2"):
        key = (pool.tobytes(), int(pd.util.hash_pandas_object(train[at.ARCHETYPE_FEATURES], index=False).sum()))
        if key not in _TYPE_CACHE:
            _TYPE_CACHE[key] = at.within_position_types(train, pool)[:2]
        return _TYPE_CACHE[key][0 if grouping == "archetype" else 1]
    return train["combine_position" if grouping == "position" else grouping].to_numpy()


class FoldMaker:
    """폴드마다 묶음 이름과 결측을 채운 X를 만든다. 같은 검증 선수 · 같은 묶음이면 다시 쓰도록 저장한다.

    fill="regression" : 나머지 컴바인 기록으로 추정 (본 분석, D48). 어느 묶음이든 X가 똑같아 묶는 방식만 비교하게 된다.
    fill="group"      : 묶음별 중앙값 (민감도, 예전 방식). 묶는 방식이 결측을 채우는 값에도 영향을 준다.
    """

    def __init__(self, train: pd.DataFrame, x_cols: list[str], fill: str = "regression"):
        self.train, self.x_cols, self.fill, self.cache = train, x_cols, fill, {}

    def _filled(self, d: pd.DataFrame, pool: np.ndarray, held_out: np.ndarray) -> np.ndarray:
        if self.fill == "group":
            return WithinGroupMedianImputer(self.x_cols, group_col="g").fit(d.iloc[pool]).transform(d)[self.x_cols].to_numpy(float)
        key = ("X", held_out.tobytes())
        if key not in self.cache:
            A = RobustScaler().fit(d.iloc[pool][self.x_cols]).transform(d[self.x_cols])
            self.cache[key] = IterativeImputer(max_iter=20, random_state=config.SEED).fit(A[pool]).transform(A)
        return self.cache[key]

    def __call__(self, held_out: np.ndarray, grouping: str) -> tuple[np.ndarray, np.ndarray]:
        key = (grouping, held_out.tobytes())
        if key not in self.cache:
            pool = np.setdiff1d(np.arange(len(self.train)), held_out)
            d = self.train[self.x_cols].assign(g=_group_labels(self.train, pool, grouping))
            self.cache[key] = (d["g"].to_numpy(), self._filled(d, pool, held_out))
        return self.cache[key]


def permute_within(y: np.ndarray, g: np.ndarray, n_perm: int, seed: int = config.SEED) -> np.ndarray:
    """첫 열은 원래 값, 나머지 열은 묶음 안에서 뒤섞은 값."""
    rng = np.random.default_rng(seed)
    Y = np.repeat(y[:, None], n_perm + 1, axis=1)
    for name in np.unique(g):
        i = np.flatnonzero(g == name)
        Y[i, 1:] = rng.permuted(np.repeat(y[i][:, None], n_perm, axis=1), axis=0)
    return Y


def evaluate(train: pd.DataFrame, y: pd.Series, grouping: str, maker: FoldMaker, perm_groups: np.ndarray | None = None, n_perm: int = 0) -> dict[str, object]:
    """한 Z × 한 묶음의 5×5 교차검증. `fold_error`는 폴드별 오차를 전체 분산으로 나눈 값이다.

    `r_same_position`은 **같은 검증 폴드, 같은 포지션 선수끼리** 예측과 실제 값이 같은 방향으로 움직이는 정도다.
    어느 묶음으로 예측했든 똑같이 "같은 포지션 안에서 누가 더 나은가"로 채점하므로 보조 잣대로 쓴다.
    """
    use = np.flatnonzero(y.notna().to_numpy())
    v = y.to_numpy(float)[use]
    Y = permute_within(v, perm_groups[use], n_perm) if n_perm else v[:, None]
    cv = RepeatedStratifiedKFold(n_splits=config.CV_N_SPLITS, n_repeats=config.CV_N_REPEATS, random_state=config.SEED)
    pos = train["combine_position"].to_numpy()[use]
    sse, sse_group, sst, folds, same_pos = np.zeros(Y.shape[1]), np.zeros(Y.shape[1]), np.zeros(Y.shape[1]), [], []
    for i, j in cv.split(use, pos):
        g, X = maker(use[j], grouping)
        tr, va = use[i], use[j]
        my, my_new = _group_center(Y[i], g[tr], g[va])
        mx, mx_new = _group_center(X[tr], g[tr], g[va])
        pred = my_new + _ridge_predict(X[tr] - mx, Y[i] - my, X[va] - mx_new)
        e, eg, et = ((Y[j] - pred) ** 2).sum(axis=0), ((Y[j] - my_new) ** 2).sum(axis=0), ((Y[j] - Y[i].mean(axis=0)) ** 2).sum(axis=0)
        sse, sse_group, sst = sse + e, sse_group + eg, sst + et
        folds.append((e[0] / len(j), eg[0] / len(j)))
        a, b = (pd.Series(x) - pd.Series(x).groupby(pos[j]).transform("mean") for x in (pred[:, 0], Y[j, 0]))
        same_pos.append((float(a @ b), float(a @ a), float(b @ b)))
    within = 1 - sse / sse_group
    scale = sst[0] / (config.CV_N_REPEATS * len(use))
    out = {"n": len(use), "r2_total": float(1 - sse[0] / sst[0]), "r2_group": float(1 - sse_group[0] / sst[0]), "r2_within": float(within[0]),
           "fold_error": np.array(folds) / scale}
    if n_perm:
        out["p_value"] = float((1 + (within[1:] >= within[0]).sum()) / (1 + n_perm))
        out["chance_95"] = float(np.quantile(within[1:], 0.95))
    ab, aa, bb = np.array(same_pos).sum(axis=0)
    out["r_same_position"] = float(ab / np.sqrt(aa * bb)) if aa > 0 else 0.0
    out["fold_r"] = np.array([x / np.sqrt(y * w) if y * w > 0 else 0.0 for x, y, w in same_pos])
    return out


def corrected_se(d: np.ndarray) -> float:
    """반복 교차검증 차이의 Nadeau–Bengio 보정 표준오차."""
    return float(np.sqrt((1 / len(d) + 1 / (config.CV_N_SPLITS - 1)) * d.var(ddof=1)))


def _compare(a: dict, b: dict, name_a: str = "a", name_b: str = "b") -> tuple[float, float, str]:
    """전체 R²의 차이(a - b), 보정 SE, 판정. 차이가 SE의 2배를 넘을 때만 낫다고 본다 (D30)."""
    d = b["fold_error"][:, 0] - a["fold_error"][:, 0]
    se = corrected_se(d)
    return float(d.mean()), se, name_a if d.mean() > 2 * se else name_b if d.mean() < -2 * se else "차이 없음"


# =====================================================================
# [단계: 비교] Z 17개 × 묶음 2개
# =====================================================================
def link_table(inputs: dict, x_cols: list[str], n_perm: int = N_PERM, extra: tuple[str, ...] = (), fill: str = "regression") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Z × 묶음) 긴 표와, Z마다 두 묶음을 나란히 놓은 비교 표. `extra`는 해석을 돕는 참고 묶음이다(BH 보정에는 넣지 않는다)."""
    train, z, passed = inputs["train"], inputs["z"], inputs["passed"]
    maker = FoldMaker(train, x_cols, fill)
    full = {"position": train["combine_position"].to_numpy(), "archetype": inputs["labels"].to_numpy(), "sub_position": train["sub_position"].to_numpy()}
    long, pairs = [], []
    for _, r in passed.iterrows():
        res = {g: evaluate(train, z[r["column"]], g, maker, full.get(g), n_perm if g in full else 0) for g in [*GROUPINGS, *extra]}
        for g, o in res.items():
            long.append({"z": r["column"], "label": r["label"], "family": r["family"], "use": r["use"], "grouping": g,
                         **{k: o.get(k, np.nan) for k in ("n", "r2_group", "r2_within", "chance_95", "p_value", "r2_total", "r_same_position")}})
        d, se, better = _compare(res["archetype"], res["position"], "아키타입", "포지션")
        dr = res["archetype"]["fold_r"] - res["position"]["fold_r"]
        row = {"z": r["column"], "label": r["label"], "use": r["use"], "n": res["position"]["n"], "reliability": r["reliability"],
               "r2_total_position": res["position"]["r2_total"], "r2_total_archetype": res["archetype"]["r2_total"], "delta": d, "se": se, "better": better,
               "r_same_position": res["position"]["r_same_position"], "r_same_archetype": res["archetype"]["r_same_position"], "r_delta": float(dr.mean()), "r_se": corrected_se(dr)}
        if "none" in res:
            row["r2_total_none"] = res["none"]["r2_total"]
        pairs.append(row)
    long, pairs = pd.DataFrame(long), pd.DataFrame(pairs)
    long["q_value"] = np.nan
    if n_perm:
        main = long["grouping"].isin(GROUPINGS)
        long.loc[main, "q_value"] = _bh_q(long.loc[main, "p_value"])
        long["linked"] = long["q_value"] < 0.05
    return long.round(4), pairs.round(4)


def side_by_side(long: pd.DataFrame) -> pd.DataFrame:
    """Z마다 한 줄: 두 묶음에서의 연결의 세기(묶음 안 R²)와 q값, 연결이 보이는지."""
    d = long[long["grouping"].isin(GROUPINGS)]
    t = d.pivot(index="z", columns="grouping", values=["r2_group", "r2_within", "chance_95", "q_value", "linked"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    info = d.drop_duplicates("z").set_index("z")[["label", "use", "n"]]
    return info.join(t).reset_index()


def always_linked(out: dict) -> list[str]:
    """본 분석과 민감도 두 가지, 두 묶음에서 **모두** 연결이 보인 Z."""
    sets = [set(t.loc[(t["grouping"] == g) & t["linked"].astype(bool), "z"]) for t in (out["long"], out["long_core"], out["long_group"]) for g in GROUPINGS]
    return [c for c in out["pairs"]["z"] if all(c in x for x in sets)]


def drivers(inputs: dict, columns: list[str]) -> pd.DataFrame:
    """연결이 보인 Z와 컴바인 값 하나하나의 묶음 안 상관. 어떤 능력이 연결을 만드는지 읽는 용도다 (대치하지 않은 값)."""
    train, z = inputs["train"], inputs["z"]
    groups = {"position": train["combine_position"], "archetype": inputs["labels"]}
    cols = {}
    for c in columns:
        for name, g in groups.items():
            def r(x):
                ok = train[x].notna() & z[c].notna()
                a, b = train.loc[ok, x], z.loc[ok, c]
                return (a - a.groupby(g[ok]).transform("mean")).corr(b - b.groupby(g[ok]).transform("mean"))
            cols[(c, name)] = [round(float(r(x)), 2) for x in X_MAIN]
    return pd.DataFrame(cols, index=X_MAIN)


def check_ridge_matches_sklearn(inputs: dict) -> float:
    """직접 쓴 다중 타깃 Ridge가 `RidgeCV`와 같은 예측을 내는지 확인한다 (최대 차이)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    _, X = FoldMaker(inputs["train"], X_MAIN)(np.arange(80), "none")
    y = inputs["z"][["rookie_snaps_reg", "career_start_rate"]].to_numpy(float)
    ours = _ridge_predict(X[80:], y[80:], X[:80])
    sk = np.column_stack([make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[80:], y[80:, j]).predict(X[:80]) for j in range(2)])
    return float(np.abs(ours - sk).max() / y.std())


# =====================================================================
# [단계: 그림] 보고서용 (영문 라벨)
# =====================================================================
Z_EN = {
    "rookie_snaps_reg": "Rookie snaps", "starter_flag": "Starter (top 1/3 snaps)", "career_start_rate": "Career start rate",
    "dl_avg_get_off": "DL get-off time", "dl_pressure_rate": "DL pressure rate", "ol_avg_peak_pressure_prob": "OL peak pressure prob.",
    "ol_pressure_allowed_rate": "OL pressure allowed", "ol_avg_time_to_pressure_allowed": "OL time held", "wrte_avg_separation": "WR/TE separation",
    "wrte_target_rate": "WR/TE target rate", "wrte_avg_yac_oe": "WR/TE YAC over expected",
}


def plot_link(long: pd.DataFrame, pairs: pd.DataFrame, save: bool = True):
    """왼쪽: 묶음별 전체 R² (채운 점 = 컴바인과의 연결이 보임, q < 0.05), 오른쪽: 아키타입 - 포지션 차이와 보정 SE의 2배."""
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e3e3e3"
    color = {"position": "#257de0", "archetype": "#f47230"}
    order = pairs.assign(top=pairs[["r2_total_position", "r2_total_archetype"]].max(axis=1)).sort_values(["use", "top"], ascending=[True, False])["z"].tolist()
    y = {c: len(order) - 1 - i for i, c in enumerate(order)}
    fig, (ax, dx) = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True, width_ratios=[1.3, 1])
    for g, off in (("position", 0.14), ("archetype", -0.14)):
        d = long[long["grouping"] == g].set_index("z")
        for c in order:
            ax.plot(d.loc[c, "r2_total"], y[c] + off, "o", ms=8, mec=color[g], mew=1.6, color=color[g] if d.loc[c, "linked"] else "white")
        ax.plot([], [], "o", ms=8, color=color[g], label={"position": "grouped by official position", "archetype": "grouped by type within position"}[g])
    ax.plot([], [], "o", ms=8, mec=muted, mew=1.6, color="white", label="hollow: no visible link (q ≥ 0.05)")
    p = pairs.set_index("z")
    for c in order:
        dx.errorbar(p.loc[c, "delta"], y[c], xerr=2 * p.loc[c, "se"], fmt="o", ms=6, color=ink, elinewidth=1.4)
    for a in (ax, dx):
        a.axvline(0, color=muted, lw=1)
        a.grid(axis="x", color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=muted, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
    n = p["n"]
    ax.set_yticks([y[c] for c in order], [f"{Z_EN[c.removesuffix('_blup')]}{' (adjusted)' if c.endswith('_blup') else ''}  n={n[c]}" for c in order], color=ink)
    ax.set_xlabel("cross-validated R² (group mean + combine, same denominator)", color=muted, fontsize=9)
    dx.set_xlabel("type within position − position, ± 2 corrected SE", color=muted, fontsize=9)
    ax.set_title("How well combine data predicts each outcome", loc="left", fontsize=10, color=ink)
    dx.set_title("Difference between the two groupings", loc="left", fontsize=10, color=ink)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    if save:
        fig.savefig(config.fig_path(11, "z_link"), dpi=config.FIG_DPI)
    return fig


TABLES = ("long", "pairs", "long_core", "pairs_core", "long_group", "pairs_group")


def run_z_link(save: bool = True, n_perm: int = N_PERM) -> dict[str, object]:
    """본 분석(X 9개, 묶음과 무관한 결측 추정)과 민감도 두 가지(X 17개, 묶음별 중앙값 대치)를 실행한다. 약 5분."""
    config.ensure_dirs()
    inputs = load_inputs()
    out = dict(inputs)
    out["long"], out["pairs"] = link_table(inputs, X_MAIN, n_perm, extra=("none", *REFERENCES))
    out["long_core"], out["pairs_core"] = link_table(inputs, X_CORE, n_perm)
    out["long_group"], out["pairs_group"] = link_table(inputs, X_MAIN, n_perm, fill="group")
    if save:
        import matplotlib.pyplot as plt

        for name in TABLES:
            out[name].to_csv(config.TABLES_DIR / f"11_link_{name}.csv", index=False)
        plt.close(plot_link(out["long"], out["pairs"]))
    n = out["long"][out["long"]["grouping"].isin(GROUPINGS)].groupby("grouping")["linked"].sum()
    print(f"[확인된 결과] 연결이 보인 Z (q < 0.05): 포지션 {n['position']}개, 아키타입 {n['archetype']}개 / {len(out['pairs'])}개 | 우열: {out['pairs']['better'].value_counts().to_dict()}")
    return out


def load_or_run(force: bool = False) -> dict[str, object]:
    """저장된 표가 모두 있으면 불러오고, 없거나 force=True면 다시 계산한다."""
    paths = {name: config.TABLES_DIR / f"11_link_{name}.csv" for name in TABLES}
    if force or not all(p.exists() for p in paths.values()):
        return run_z_link(save=True)
    return load_inputs() | {name: pd.read_csv(p) for name, p in paths.items()}


if __name__ == "__main__":
    run_z_link()
