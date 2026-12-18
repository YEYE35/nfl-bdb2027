"""[컴바인 → 실전 움직임 → 성과] Stage 14 — 포지션 안의 유형마다 컴바인이 실전으로 이어지는 정도가 다른가.

계획서의 핵심 질문 "어떤 유형에서 체력장 능력이 실전으로 잘 이어지고 어디서 깎이는가"를 본다. 아키타입은 공식 포지션 안을
둘로 나눈 유형(Stage 5)이다. 규칙은 돌리기 전에 reports/eda.md 6.11(D52·D54)과 6.13(D71~D76)에 적었다.

1. 기울기 지도: 묶음 평균을 뺀 X → Y, X → Z, Y → Z의 기울기를 유형마다 구하고, **같은 포지션의 두 유형**이 다른지 검정한다.
2. 반박 검사: 유형에는 세부 포지션이 섞여 있다. 맡은 일이 달라 생긴 차이를 빼고(유형 × 세부 포지션 평균을 뺌) 다시 본다.
3. 예측: 모두 같은 계수 / 묶음마다 따로 학습 / 공통 계수 + 묶음별 차이(부분 풀링)를 같은 폴드에서 비교한다.

Train 선수만 쓴다. 기울기는 값이 있는 선수만 쓰고(대치 안 함), 예측은 Stage 11과 같은 결측 추정을 쓴다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from src import config
from src.features.archetypes import POSITIONS
from src.features.game_targets import Y_TARGETS
from src.modeling import z_composite as zp
from src.modeling import z_link as zl
from src.modeling.regression import _BLUE, _GREEN, _INK, _MUTED, _ORANGE, _TARGET_EN, _bh_q, _clean, _plt

# 움직임 4개. 부호 -1은 "작을수록 좋은" 값이라 뒤집어, 기울기가 양수면 "컴바인에서 좋을수록 실전에서도 크다"가 되게 한다
X_MOVES = {"tr40_smax_mean": ("40야드 최고속도", 1, "40-yd top speed"), "tr40_t10yd_mean": ("출발 후 10야드", -1, "10-yd burst"),
           "vertical": ("수직 점프", 1, "Vertical jump"), "broad_jump": ("제자리멀리뛰기", 1, "Broad jump")}
MAIN_PAIRS = [("tr40_smax_mean", "g_smax_top5pct_mean"), ("tr40_t10yd_mean", "g_accel_tan_p99")]   # 물리 축이 같은 두 쌍 (D52)
GROUPS = {"archetype": "아키타입", "position": "포지션", "weight2": "체중 묶음"}      # 아키타입 · 체중 묶음은 포지션 안을 둘로 나눈 것
N_BOOT, N_WILD, MIN_GROUP = 1000, 2000, 15
RHOS = (0.0, 0.25, 0.5, 1.0)      # 부분 풀링에서 묶음별 차이를 허용하는 정도. 0이면 모두 같은 계수


# =====================================================================
# [데이터: 컴바인+경기 통합] [단계: 데이터 로딩]
# =====================================================================
def load_inputs() -> dict[str, object]:
    """Stage 13의 입력에, 전체 Train을 기준으로 매긴 종합 점수와 묶음 이름을 붙인다 (설명용 기울기에만 쓴다)."""
    inputs = zl.load_inputs()
    train, everyone = inputs["train"], np.arange(len(inputs["train"]))
    score = zp.CompositeScore(inputs)
    v = pd.DataFrame({c: train[c].astype(float) * s for c, (_, s, _) in X_MOVES.items()})
    for t in Y_TARGETS:
        v[t] = train[t].astype(float).where(~train["low_exposure"].astype(bool))
    v["composite"] = score(everyone)["composite"]
    groups = {"archetype": inputs["labels"].to_numpy(), "position": score.pos, "weight2": zl._group_labels(train, everyone, "weight2")}
    return inputs | {"score": score, "values": v, "groups": groups}


# =====================================================================
# [단계: 기울기] 묶음별 기울기와 "모두 같은가" 검정
# =====================================================================
def _moments(x: np.ndarray, y: np.ndarray, W: np.ndarray, cell: np.ndarray, to_group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """가중치 W(선수 × 반복)로 칸(cell)마다 평균을 뺀 Sxy, Sxx를 묶음별로 더한다."""
    n = cell.T @ W
    safe = np.where(n > 0, n, 1.0)
    mx, my = cell.T @ (W * x[:, None]) / safe, cell.T @ (W * (y if y.ndim == 2 else y[:, None])) / safe
    sxy = cell.T @ (W * x[:, None] * (y if y.ndim == 2 else y[:, None])) - n * mx * my
    sxx = cell.T @ (W * x[:, None] ** 2) - n * mx**2
    return to_group.T @ sxy, to_group.T @ sxx


def slopes(x: np.ndarray, y: np.ndarray, g: np.ndarray, within: np.ndarray | None = None, seed: int = config.SEED) -> dict[str, object]:
    """묶음마다 기울기와 95% 구간, 그리고 "기울기가 같다"의 p값.

    묶음 이름이 "포지션-유형"이면 "같은 포지션의 유형끼리는 기울기가 같다"를 검정한다(D74). 포지션끼리 다른 것은 세지 않는다.

    within을 주면 (묶음 × within) 평균을 뺀다. 단위는 묶음 평균을 뺀 뒤의 표준편차 하나로 맞춰, 묶음끼리 바로 비교할 수 있다.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    keep = pd.Series(g[ok]).groupby(g[ok]).transform("size").to_numpy() >= MIN_GROUP
    i = np.flatnonzero(ok)[keep]
    x, y, g = x[i], y[i], g[i]
    c = g if within is None else np.array([f"{a}|{b}" for a, b in zip(g, within[i])])
    demean = lambda v: v - pd.Series(v).groupby(c).transform("mean").to_numpy()
    sd_x, sd_y = (demean(v).std() for v in (x, y))
    x, y = x / sd_x, y / sd_y
    names, gi = np.unique(g, return_inverse=True)
    cells, ci = np.unique(c, return_inverse=True)
    cell = np.eye(len(cells))[ci]
    to_group = np.zeros((len(cells), len(names)))
    to_group[ci, gi] = 1
    one = np.ones((len(x), 1))
    sxy, sxx = _moments(x, y, one, cell, to_group)
    b, common = (sxy / sxx).ravel(), float(sxy.sum() / sxx.sum())
    parents, pi = np.unique([str(k).split("-")[0] if "-" in str(k) else "all" for k in names], return_inverse=True)
    up = np.eye(len(parents))[pi]                           # 묶음 → 검정에서 "기울기가 같다"고 놓는 단위 (포지션 또는 전체)
    shared = ((up.T @ sxy) / (up.T @ sxx)).ravel()[pi][gi]

    rng = np.random.default_rng(seed)
    W = np.zeros((len(x), N_BOOT))                          # 묶음 안에서 선수를 다시 뽑는다
    for k in range(len(names)):
        m = np.flatnonzero(gi == k)
        W[m] = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=N_BOOT).T
    bxy, bxx = _moments(x, y, W, cell, to_group)
    boot = bxy / np.where(bxx > 1e-9, bxx, np.nan)
    low, high = np.nanpercentile(boot, [2.5, 97.5], axis=1)

    xc, yc = demean(x), demean(y)                           # 같은 기울기가 맞다고 놓고 잔차의 부호만 섞는다
    fitted = shared * xc
    r = yc - fitted
    Y = fitted[:, None] + r[:, None] * rng.choice([-1.0, 1.0], size=(len(x), N_WILD))
    Y = np.column_stack([yc, Y])
    sxy_s, _ = _moments(xc, Y, np.ones_like(Y), cell, to_group)
    syy = ((Y - cell @ ((cell.T @ Y) / cell.sum(axis=0)[:, None])) ** 2).sum(axis=0)
    gain = (sxy_s**2 / sxx).sum(axis=0) - ((up.T @ sxy_s) ** 2 / (up.T @ sxx)).sum(axis=0)
    f = gain / (syy - (sxy_s**2 / sxx).sum(axis=0))
    p = float((1 + (f[1:] >= f[0]).sum()) / (1 + N_WILD))
    sd_in = np.sqrt(sxx.ravel() / np.bincount(gi))
    corr = [float(np.corrcoef(xc[gi == k], yc[gi == k])[0, 1]) for k in range(len(names))]
    return {"names": names, "n": np.bincount(gi), "slope": b, "low": low, "high": high, "common": common, "p_same": p, "x_sd": sd_in, "corr": corr}


PATHS = {"X → Y": [(x, y) for x in X_MOVES for y in Y_TARGETS], "X → Z": [(x, "composite") for x in X_MOVES], "Y → Z": [(y, "composite") for y in Y_TARGETS]}


def slope_map(inputs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(경로 × 묶음 방식 × 묶음) 기울기 표와, 기울기가 같은지 검정한 표. `check`가 '세부 포지션까지 뺌'인 줄이 반박 검사다.

    아키타입과 체중 묶음은 "같은 포지션의 두 묶음이 같은가", 포지션은 "다섯 포지션이 같은가"를 검정한다.
    세부 포지션은 드래프트 이후 정보라 이 해석에만 쓴다.
    """
    v, groups, long, tests = inputs["values"], inputs["groups"], [], []
    sub = inputs["train"]["sub_position"].to_numpy()
    for path, pairs in PATHS.items():
        for grouping in GROUPS:
            for check, within in (("묶음 평균만 뺌", None), ("세부 포지션까지 뺌", sub)):
                for a, b in pairs:
                    r = slopes(v[a].to_numpy(float), v[b].to_numpy(float), groups[grouping], within)
                    key = {"path": path, "grouping": grouping, "check": check, "from": a, "to": b, "main": (a, b) in MAIN_PAIRS}
                    long += [{**key, "group": n, "n": int(m), "slope": s, "low": lo, "high": hi, "corr": c, "x_sd": sd}
                             for n, m, s, lo, hi, c, sd in zip(r["names"], r["n"], r["slope"], r["low"], r["high"], r["corr"], r["x_sd"])]
                    tests.append({**key, "n": int(r["n"].sum()), "n_groups": len(r["names"]), "common_slope": r["common"], "min_slope": r["slope"].min(), "max_slope": r["slope"].max(), "p_same": r["p_same"]})
    tests = pd.DataFrame(tests)
    tests["q_same"] = tests.groupby(["path", "grouping", "check"])["p_same"].transform(lambda p: _bh_q(p))
    return pd.DataFrame(long).round(4), tests.round(4)


def slope_by_position(inputs: dict) -> pd.DataFrame:
    """주 비교 두 쌍을 포지션마다 따로 검정한다. BH 보정은 쌍마다 포지션끼리 한다 (D74)."""
    v, g, w, rows = inputs["values"], inputs["groups"]["archetype"], inputs["train"]["combine_weight"], []
    for a, b in MAIN_PAIRS:
        for p in POSITIONS:
            m = inputs["groups"]["position"] == p
            size = pd.Series(g[m])[(v.loc[m, a].notna() & v.loc[m, b].notna()).to_numpy()].value_counts()
            if (size >= MIN_GROUP).sum() < 2:
                rows.append({"from": a, "to": b, "position": p, "note": "15명 미만인 유형이 있어 비교하지 않음"})
                continue
            r = slopes(v.loc[m, a].to_numpy(float), v.loc[m, b].to_numpy(float), g[m])
            order = np.argsort([w[g == k].mean() for k in r["names"]])
            row = {"from": a, "to": b, "position": p}
            for side, k in zip(("light", "heavy"), order):
                row |= {side: r["names"][k], f"n_{side}": int(r["n"][k]), f"slope_{side}": r["slope"][k], f"low_{side}": r["low"][k], f"high_{side}": r["high"][k]}
            rows.append(row | {"p_same": r["p_same"], "note": ""})
    t = pd.DataFrame(rows)
    t["q_same"] = t.groupby("from")["p_same"].transform(_bh_q)
    return t.round(4)


# =====================================================================
# [단계: 예측] 같은 계수 / 따로 학습 / 부분 풀링
# =====================================================================
def _ridge_loo(X: np.ndarray, y: np.ndarray, X_new: np.ndarray) -> tuple[float, np.ndarray]:
    """표준화하지 않은 Ridge. (LOO 오차, 예측)을 돌려준다. 규제 세기는 LOO 오차로 고른다."""
    mx, my = X.mean(axis=0), y.mean()
    U, d, Vt = np.linalg.svd(X - mx, full_matrices=False)
    r = y - my
    Uty, best = U.T @ r, (np.inf, None)
    for a in zl.ALPHAS:
        f = d**2 / (d**2 + a)
        err = float((((r - U @ (f * Uty)) / (1 - (U**2 @ f + 1 / len(y)))) ** 2).mean())
        if err < best[0]:
            best = (err, d / (d**2 + a))
    return best[0], my + (X_new - mx) @ Vt.T @ (best[1] * Uty)


def _three_ways(X: np.ndarray, y: np.ndarray, g: np.ndarray, X_new: np.ndarray, g_new: np.ndarray) -> dict[str, np.ndarray]:
    """묶음 평균을 뺀 X, y를 받아 세 방식의 예측을 돌려준다."""
    m, s = X.mean(axis=0), X.std(axis=0)
    A, B = (X - m) / s, (X_new - m) / s
    out = {"같은 계수": _ridge_loo(A, y, B)[1]}
    sep = out["같은 계수"].copy()
    for k in np.unique(g):
        tr, va = g == k, g_new == k
        if tr.sum() >= MIN_GROUP and va.any():
            sep[va] = _ridge_loo(A[tr], y[tr], B[va])[1]
    out["따로 학습"] = sep
    names = np.unique(g)
    expand = lambda M, h, rho: np.hstack([M] + [rho * M * (h == k)[:, None] for k in names])
    out["부분 풀링"] = min((_ridge_loo(expand(A, g, rho), y, expand(B, g_new, rho)) for rho in RHOS), key=lambda q: q[0])[1]
    return out


def compare_pooling(inputs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """맞힐 값 × 묶음 × 학습 방식의 전체 R²와, '같은 계수' 및 묶음끼리의 짝지은 비교."""
    train, score, v = inputs["train"], inputs["score"], inputs["values"]
    maker = zl.FoldMaker(train, zl.X_MAIN)
    pos, everyone = score.pos, np.arange(len(train))
    long, pairs = [], []
    for target in [*Y_TARGETS, "composite"]:
        use = np.flatnonzero(v[target].notna().to_numpy())
        cv = RepeatedStratifiedKFold(n_splits=config.CV_N_SPLITS, n_repeats=config.CV_N_REPEATS, random_state=config.SEED)
        err, sst = {}, 0.0
        for i, j in cv.split(use, pos[use]):
            tr, va = use[i], use[j]
            y = score(np.setdiff1d(everyone, va))["composite"] if target == "composite" else v[target].to_numpy(float)
            sst += ((y[va] - y[tr].mean()) ** 2).sum()
            for g_name in GROUPS:
                g, X = maker(va, g_name)
                my, my_new = zl._group_center(y[tr][:, None], g[tr], g[va])
                mx, mx_new = zl._group_center(X[tr], g[tr], g[va])
                for way, p in _three_ways(X[tr] - mx, y[tr] - my[:, 0], g[tr], X[va] - mx_new, g[va]).items():
                    err.setdefault((g_name, way), []).append(((y[va] - p - my_new[:, 0]) ** 2).sum())
                err.setdefault((g_name, "묶음 평균만"), []).append(((y[va] - my_new[:, 0]) ** 2).sum())
        scale = sst / len(next(iter(err.values())))          # 폴드당 평균 제곱합
        for (g_name, way), e in err.items():
            long.append({"target": target, "n": len(use), "grouping": g_name, "training": way, "r2_total": 1 - np.sum(e) / sst})

        def add(a, b, question):
            d = (np.array(err[b]) - np.array(err[a])) / scale
            se = zl.corrected_se(d)
            pairs.append({"target": target, "question": question, "a": " · ".join(a), "b": " · ".join(b), "delta": d.mean(), "two_se": 2 * se,
                          "verdict": "우위" if d.mean() > 2 * se else "열위" if d.mean() < -2 * se else "차이 없음"})

        for g_name in GROUPS:
            for way in ("따로 학습", "부분 풀링"):
                add((g_name, way), (g_name, "같은 계수"), f"{way}이 같은 계수보다 나은가")
        for other in ("position", "weight2"):
            add(("archetype", "같은 계수"), (other, "같은 계수"), f"아키타입이 {GROUPS[other]}보다 나은가")
    return pd.DataFrame(long).round(4), pd.DataFrame(pairs).round(4)


def check_slopes_match_ols(inputs: dict) -> float:
    """벡터로 계산한 기울기가 묶음마다 따로 구한 일반 회귀의 기울기와 같은지 확인한다 (최대 차이)."""
    v, g = inputs["values"], inputs["groups"]["archetype"]
    a, b = MAIN_PAIRS[0]
    x, y = v[a].to_numpy(float), v[b].to_numpy(float)
    r = slopes(x, y, g)
    ok = np.isfinite(x) & np.isfinite(y) & np.isin(g, r["names"])        # 15명 미만인 유형은 뺀다
    sd = lambda q: (pd.Series(q[ok]) - pd.Series(q[ok]).groupby(g[ok]).transform("mean")).std(ddof=0)
    direct = [np.polyfit(x[ok & (g == k)], y[ok & (g == k)], 1)[0] * sd(x) / sd(y) for k in r["names"]]
    return float(np.abs(np.array(direct) - r["slope"]).max())


# =====================================================================
# [단계: 그림] 보고서용 (영문 라벨)
# =====================================================================
def plot_slopes(by_position: pd.DataFrame, save: bool = True):
    """물리 축이 같은 두 쌍의 기울기를 포지션마다 두 유형으로 나눠 그린다."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, sharex=True)
    for ax, (a, b) in zip(axes, MAIN_PAIRS):
        d = by_position[by_position["from"] == a].set_index("position").loc[POSITIONS]
        for k, (side, color, name) in enumerate((("light", _BLUE, "lighter type"), ("heavy", _ORANGE, "heavier type"))):
            y = np.arange(len(d)) + (k - 0.5) * 0.28
            ax.hlines(y, d[f"low_{side}"], d[f"high_{side}"], color=color, lw=2)
            ax.plot(d[f"slope_{side}"], y, "o", color=color, ms=7, label=name)
        for i, p in enumerate(POSITIONS):
            if pd.isna(d.loc[p, "p_same"]):
                ax.text(0.04, i, "too few players to compare", fontsize=8, color=_MUTED, va="center")
        ax.axvline(0, color=_MUTED, lw=1)
        ax.set_yticks(range(len(POSITIONS)), POSITIONS, color=_INK)
        ax.set_title(f"combine {X_MOVES[a][2].lower()} → in-game {_TARGET_EN[b].lower()}", fontsize=10, color=_INK, loc="left")
        _clean(ax)
    axes[0].set_ylim(len(POSITIONS) - 0.4, -0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=9, frameon=False)
    fig.supxlabel("standardized slope within each type (bars: 95% bootstrap interval)", fontsize=8.5, color=_MUTED)
    fig.tight_layout(rect=(0, 0.01, 1, 0.94))
    if save:
        fig.savefig(config.fig_path(14, "slopes"), dpi=config.FIG_DPI)
    return fig


def plot_pooling(long: pd.DataFrame, save: bool = True):
    """아키타입으로 묶었을 때 세 학습 방식의 전체 R² - 묶음 평균만 쓴 R²."""
    plt = _plt()
    d = long[long["grouping"] == "archetype"].pivot(index="target", columns="training", values="r2_total").loc[[*Y_TARGETS, "composite"]]
    d = d.sub(d["묶음 평균만"], axis=0)
    names = {"같은 계수": ("one shared set of slopes", _BLUE), "부분 풀링": ("partial pooling", _GREEN), "따로 학습": ("separate model per type", _ORANGE)}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for k, (way, (lab, col)) in enumerate(names.items()):
        ax.scatter(d[way], np.arange(len(d)) + (k - 1) * 0.18, s=50, color=col, label=lab, zorder=3)
    ax.axvline(0, color=_INK, lw=0.8)
    ax.set_yticks(range(len(d)), [_TARGET_EN.get(t, "Composite score") for t in d.index], color=_INK)
    ax.invert_yaxis()
    ax.set_xlabel("R² gained by combine data over the type mean", fontsize=8, color=_MUTED)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.14), ncol=3)
    _clean(ax)
    fig.tight_layout()
    if save:
        fig.savefig(config.fig_path(14, "pooling"), dpi=config.FIG_DPI)
    return fig


TABLES = ("slopes", "slope_tests", "slope_by_position", "pooling", "pooling_pairs")


def run_archetype_transfer(save: bool = True) -> dict[str, object]:
    """기울기 지도, 검정, 학습 방식 비교를 실행한다. 약 2분."""
    config.ensure_dirs()
    inputs = load_inputs()
    out = dict(inputs)
    out["slopes"], out["slope_tests"] = slope_map(inputs)
    out["slope_by_position"] = slope_by_position(inputs)
    out["pooling"], out["pooling_pairs"] = compare_pooling(inputs)
    if save:
        for name in TABLES:
            out[name].to_csv(config.TABLES_DIR / f"14_{name}.csv", index=False)
        plot_slopes(out["slope_by_position"])
        plot_pooling(out["pooling"])
    return out


def load_or_run(force: bool = False) -> dict[str, object]:
    """저장된 표가 모두 있으면 불러오고, 없거나 force=True면 다시 계산한다."""
    paths = {name: config.TABLES_DIR / f"14_{name}.csv" for name in TABLES}
    if force or not all(p.exists() for p in paths.values()):
        return run_archetype_transfer(save=True)
    return load_inputs() | {name: pd.read_csv(p) for name, p in paths.items()}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_archetype_transfer()
