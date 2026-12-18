"""[컴바인 → 실전 움직임 → 실전 성과] Stage 8 — X → Y → Z 가운데 어디서 연결이 끊기는가.

X = 컴바인 핵심 피처(`FS-Core` 19개), Y = 경기 트래킹으로 잰 움직임 5개, Z = 출전량·생산성 지표.
X → Y는 Stage 6에서 봤다. 여기서는 Y → Z를 재고, 같은 선수·같은 폴드에서 X → Z와 나란히 놓는다.

입력: Stage 4 `master_player_table`(Train만) + Stage 3 `game_play_peaks` + 원본 `player_play.csv`
산출: reports/tables/8_*.csv, reports/figures/8_*.png

실행 전에 정한 규칙:
- Test 102명은 쓰지 않는다. Y는 정규시즌 노출 20플레이 이상, Z의 성과 평균은 기록 20개 이상인 선수만 본다.
- Z는 컴바인과의 관계가 아니라 **신뢰도**로 고른다. 0.5 이상이 주 분석이고, EPA는 신뢰도가 낮지만 가장 널리 쓰는 성과
  지표라 참고용으로 함께 본다. 신뢰도가 더 낮거나 인원이 50명 미만인 지표는 표에만 남긴다.
- 상관은 하위 포지션(EDGE, IDL 등) 평균을 뺀 값으로 본다. 여기서는 예측이 아니라 설명이 목적이라 드래프트 이후
  정보인 하위 포지션을 통제해도 된다. 포지션만 뺀 값도 나란히 둔다.
- Z는 모두 "클수록 좋음"이 되도록 부호를 맞춘다 (`dl_avg_get_off`, `ol_*`는 뒤집는다).
- Y와 Z를 같은 경기에서 재면 그 경기의 상황(상대, 점수 차)이 둘 다에 들어간다. 그래서 경기를 반으로 나눠 Y와 Z를
  서로 다른 경기에서 잰 상관도 본다. 이 값을 두 지표의 신뢰도로 나누면 잡음을 걷어낸 상관이 된다.
- 여러 번 비교하므로 Benjamini–Hochberg q값으로 보정한다. 상관은 인과가 아니다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from src import config
from src.features.game_targets import Y_RAW, Y_TARGETS, Z_TARGETS, load_game_meta, load_z_plays
from src.features.preprocessing import WithinGroupCenterer, WithinGroupMedianImputer, split_xyz
from src.modeling.regression import _BLUE, _GREEN, _INK, _MUTED, _ORANGE, _TARGET_EN, _bh_q, _clean, _plt, load_stage6_inputs

LOWER_IS_BETTER = {"dl_avg_get_off", "ol_pressure_allowed_rate", "ol_avg_peak_pressure_prob"}
MIN_RELIABILITY, MIN_PLAYERS = 0.5, 50
REFERENCE_Z = ("avg_epa_for_team",)
_Z_EN = {
    "rookie_snaps_reg": "Regular-season snaps", "avg_epa_for_team": "Team EPA while on field", "wrte_avg_separation": "Separation at throw (WR, TE)",
    "wrte_target_rate": "Targets per route (WR, TE)", "wrte_avg_yac_oe": "YAC over expected (WR, TE)", "ol_pressure_allowed_rate": "Pressure avoided (OL)",
    "ol_avg_peak_pressure_prob": "Low pressure probability (OL)", "dl_avg_get_off": "Get-off quickness (DL)", "dl_pressure_rate": "Pass-rush pressure rate (DL)",
}


# =====================================================================
# [단계: 데이터] X·Y·Z 표
# =====================================================================
def load_inputs() -> dict[str, pd.DataFrame]:
    """Train 408명의 info·X(핵심)·Y·Z. Z는 클수록 좋음으로 부호를 맞추고 스냅 수는 제곱근으로 바꾼다."""
    train_df, _ = load_stage6_inputs()
    d = split_xyz(train_df, core=True)
    d["Z"] = d["Z"].astype(float).copy()
    for c in LOWER_IS_BETTER:
        d["Z"][c] = -d["Z"][c]
    d["Z"]["rookie_snaps_reg"] = np.sqrt(d["Z"]["rookie_snaps_reg"])
    return d


def z_roles(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Z마다 분석에 쓸 수 있는 인원과 신뢰도, 그리고 역할(주 분석 / 참고 / 표에만)."""
    rel = pd.read_csv(config.TABLES_DIR / "3_target_reliability.csv").set_index("column")["reliability"]
    ok, rows = d["Y"].notna().all(axis=1), []
    for c, (label, pos, _) in Z_TARGETS.items():
        n, r = int((d["Z"][c].notna() & ok).sum()), rel.get(c, np.nan)
        main = c == "rookie_snaps_reg" or (r >= MIN_RELIABILITY and n >= MIN_PLAYERS)
        rows.append({"z": c, "label": label, "positions": "·".join(pos), "n": n, "reliability": r,
                     "role": "주 분석" if main else "참고" if c in REFERENCE_Z else "표에만"})
    return pd.DataFrame(rows)


def _resid(x: pd.Series, g: pd.Series) -> pd.Series:
    return x - x.groupby(g.reindex(x.index)).transform("mean")


# =====================================================================
# [단계: 분석 A] Y → Z 상관 지도
# =====================================================================
def yz_correlation(d: dict[str, pd.DataFrame], roles: pd.DataFrame) -> pd.DataFrame:
    """그룹 평균을 뺀 순위의 상관(튀는 값에 덜 흔들린다)과 95% 구간, 다중비교 보정 q값."""
    rows = []
    for _, z in roles.iterrows():
        for y in Y_TARGETS:
            a = pd.concat([d["Y"][y].rename("y"), d["Z"][z["z"]].rename("z"), d["info"][["combine_position", "sub_position"]]], axis=1).dropna()
            row = {"z": z["z"], "role": z["role"], "y": y, "y_ko": Y_TARGETS[y], "n": len(a)}
            for how, g in (("pos", a["combine_position"]), ("sub", a["sub_position"])):
                r = float(_resid(a["y"].rank(), g).corr(_resid(a["z"].rank(), g)))
                row[f"r_within_{how}"] = round(r, 3)
            df = len(a) - a["sub_position"].nunique() - 1
            half = 1.96 / np.sqrt(df - 1)
            row |= {"ci_low": round(float(np.tanh(np.arctanh(r) - half)), 3), "ci_high": round(float(np.tanh(np.arctanh(r) + half)), 3),
                    "p_value": round(float(2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r**2)), df)), 4)}
            rows.append(row)
    out = pd.DataFrame(rows)
    used = out["role"] != "표에만"
    out["q_value"] = np.nan
    out.loc[used, "q_value"] = _bh_q(out.loc[used, "p_value"])
    return out


# =====================================================================
# [단계: 분석 B] 같은 경기에서 잰 탓은 아닌가 · 많이 뛴 탓은 아닌가
# =====================================================================
def cross_game_correlation(d: dict[str, pd.DataFrame], roles: pd.DataFrame, n_rep: int = 40, seed: int = config.SEED) -> pd.DataFrame:
    """경기를 반씩 나눠 Y는 한쪽, Z는 다른 쪽에서 잰 상관(하위 포지션 평균 제거)과, 신뢰도로 보정한 상관."""
    games, _ = load_game_meta()
    peaks = pd.read_parquet(config.PROCESSED_FILES["game_play_peaks"])
    sub = d["info"]["sub_position"]
    exposed = d["Y"].index[d["Y"].notna().all(axis=1)]
    peaks = peaks[peaks["season_type"].isin(config.TARGET_SEASON_TYPES) & peaks["nfl_id"].isin(exposed)]
    plays = load_z_plays(games, d["info"])
    main = [z for z in roles.loc[roles["role"] != "표에만", "z"] if z in plays]
    game_ids = pd.concat([peaks[["nfl_id", "game_id"]]] + [plays[z][["nfl_id", "game_id"]] for z in main]).drop_duplicates()
    rng = np.random.default_rng(seed)
    halves = []
    for _ in range(n_rep):
        g = game_ids.assign(u=rng.random(len(game_ids)))
        g["half"] = g.groupby("nfl_id")["u"].rank(method="first").astype(int) % 2
        halves.append(g.drop(columns="u"))

    def one(g):
        p = peaks.merge(g, on=["nfl_id", "game_id"])
        yy = {y: p.groupby(["nfl_id", "half"])[c].agg(fn).unstack() for y, (c, fn) in Y_RAW.items()}
        rows = []
        for z in main:
            v = plays[z][plays[z]["nfl_id"].isin(exposed)].merge(g, on=["nfl_id", "game_id"]).groupby(["nfl_id", "half"])["v"].mean().unstack()
            for y, t in yy.items():
                a = pd.concat([t.add_prefix("y"), v.add_prefix("z")], axis=1).dropna()
                a = a.apply(lambda s: _resid(s, sub))
                rows.append({"z": z, "y": y, "n": len(a), "same": (a["y0"].corr(a["z0"]) + a["y1"].corr(a["z1"])) / 2,
                             "cross": (a["y0"].corr(a["z1"]) + a["y1"].corr(a["z0"])) / 2, "ryy": a["y0"].corr(a["y1"]), "rzz": a["z0"].corr(a["z1"])})
        return rows

    parts = Parallel(n_jobs=-1)(delayed(one)(g) for g in halves)
    t = pd.DataFrame([r for p in parts for r in p]).groupby(["z", "y"], sort=False).mean().reset_index()
    sign = t["z"].map(lambda c: -1.0 if c in LOWER_IS_BETTER else 1.0)
    ok = (t["ryy"] > 0.05) & (t["rzz"] > 0.05)
    out = t[["z", "y"]].assign(
        n=t["n"].round().astype(int), r_same_games=(sign * t["same"]).round(3), r_different_games=(sign * t["cross"]).round(3),
        r_noise_corrected=(sign * t["cross"] / np.sqrt(t["ryy"].clip(lower=1e-9) * t["rzz"].clip(lower=1e-9))).where(ok).clip(-1, 1).round(3))
    return out


def equal_plays_check(d: dict[str, pd.DataFrame], roles: pd.DataFrame, n_rep: int = 200, seed: int = config.SEED) -> pd.DataFrame:
    """Y → Z 상관이 "많이 뛰면 최댓값도 커진다"는 계산상의 효과인지 확인한다.

    모든 선수에게서 똑같이 20플레이만 무작위로 뽑아 Y를 다시 계산하는 일을 반복해 평균하면, 출전량과 무관한 값이 된다.
    Y가 플레이의 상위 몇 %로 정의돼 있어서 생길 수 있는 문제라, 이 값에서도 남는 관계만 믿는다.
    """
    peaks = pd.read_parquet(config.PROCESSED_FILES["game_play_peaks"])
    exposed = d["Y"].index[d["Y"].notna().all(axis=1)]
    p = peaks[peaks["season_type"].isin(config.TARGET_SEASON_TYPES) & peaks["nfl_id"].isin(exposed)]
    rng, k, sub = np.random.default_rng(seed), config.MIN_PLAYS_EXPOSURE, d["info"]["sub_position"]
    cols = {y: c for y, (c, _) in Y_RAW.items()}
    fixed = {}
    for pid, g in p.groupby("nfl_id"):
        v = g[list(cols.values())].to_numpy(float)
        idx = np.array([rng.choice(len(v), k, replace=False) for _ in range(n_rep)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed[pid] = np.nanmean(np.nanmax(v[idx], axis=1), axis=0)  # 20개 중 상위 5% = 최댓값
    fixed, rows = pd.DataFrame(fixed, index=list(cols)).T, []
    for z in roles.loc[roles["role"] != "표에만", "z"]:
        t = d["Z"].loc[exposed, z].dropna()
        t = _resid(t.rank(), sub)
        for y in Y_TARGETS:
            r_def, r_eq = (float(_resid(v.loc[t.index, y].rank(), sub).corr(t)) for v in (d["Y"], fixed))
            df = len(t) - sub.reindex(t.index).nunique() - 1
            rows.append({"z": z, "y": y, "y_ko": Y_TARGETS[y], "n": len(t), "r_as_defined": round(r_def, 3), "r_equal_plays": round(r_eq, 3),
                         "p_equal_plays": round(float(2 * stats.t.sf(abs(r_eq) * np.sqrt(df / (1 - r_eq**2)), df)), 4)})
    out = pd.DataFrame(rows)
    out["q_equal_plays"] = _bh_q(out["p_equal_plays"])
    return out


# =====================================================================
# [단계: 분석 C] 같은 폴드에서 X → Z, Y → Z, X → Ŷ → Z 비교
# =====================================================================
def _ridge_predict(X: np.ndarray, T: np.ndarray, *X_new: np.ndarray) -> list[np.ndarray]:
    """표준화 + RidgeCV. T의 열마다 규제 세기를 따로 고른다 (실제 값과 섞은 값 수백 열을 한 번에 학습)."""
    sc = StandardScaler().fit(X)
    m = RidgeCV(alphas=np.logspace(-1, 4, 21), alpha_per_target=True).fit(sc.transform(X), T)
    return [m.predict(sc.transform(v)).reshape(len(v), -1) for v in X_new]


def _design(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str], group: str) -> tuple[np.ndarray, np.ndarray]:
    """그룹 중앙값으로 채우고 그룹 중앙값을 뺀다 (학습 폴드 기준)."""
    imp = WithinGroupMedianImputer(cols, group).fit(tr)
    cen = WithinGroupCenterer(cols, group).fit(imp.transform(tr))
    return tuple(cen.transform(imp.transform(f))[cols].to_numpy(float) for f in (tr, va))


def _r2_by_column(T: np.ndarray, P: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """열마다 그룹 평균을 뺀 R² (regression.py의 `r2_within_pos`·`r2_within_sub`와 같은 정의)."""
    g = pd.Series(pos)
    t, p = (M - pd.DataFrame(M).groupby(g).transform("mean").to_numpy() for M in (T, P))
    return 1 - ((t - p) ** 2).sum(axis=0) / (t**2).sum(axis=0)


def _arrow_scores(a: pd.DataFrame, x_cols: list[str], y_cols: list[str], T: np.ndarray, group: str, seed: int) -> dict[str, np.ndarray]:
    """(폴드 × T의 열) 그룹 내부 R². X → Ŷ → Z는 X로 Y를 예측하는 모델과 Y로 Z를 예측하는 모델을 이어 붙인 것이다."""
    pos, out = a[group].to_numpy(), {k: [] for k in ("X→Z", "Y→Z", "X→Ŷ→Z", "X+Y→Z")}
    cv = RepeatedStratifiedKFold(n_splits=config.CV_N_SPLITS, n_repeats=config.CV_N_REPEATS, random_state=seed)
    for i, j in cv.split(a, pos):
        tr, va = a.iloc[i], a.iloc[j]
        t = T[i] - pd.DataFrame(T[i]).groupby(pd.Series(pos[i])).transform("mean").to_numpy()
        (Xt, Xv), (Yt, Yv) = _design(tr, va, x_cols, group), _design(tr, va, y_cols, group)
        Y_hat = _ridge_predict(Xt, Yt, Xv)[0]
        pred = dict(zip(("Y→Z", "X→Ŷ→Z"), _ridge_predict(Yt, t, Yv, Y_hat)))
        pred["X→Z"] = _ridge_predict(Xt, t, Xv)[0]
        pred["X+Y→Z"] = _ridge_predict(np.hstack([Xt, Yt]), t, np.hstack([Xv, Yv]))[0]
        for k in out:
            out[k].append(_r2_by_column(T[j], pred[k], pos[j]))
    return {k: np.array(v) for k, v in out.items()}


def compare_arrows(d: dict[str, pd.DataFrame], roles: pd.DataFrame, n_perm: int = 1000, seed: int = config.SEED) -> pd.DataFrame:
    """Z마다 네 경로의 교차검증 점수와 순열검정 p값을 포지션 안, 하위 포지션 안 두 수준에서 구한다.

    DL처럼 EDGE와 IDL이 섞인 포지션은 포지션 안의 점수가 "어느 쪽인지 맞힌" 몫일 수 있어 하위 포지션 안의 점수를 함께 본다.
    순열검정은 같은 그룹 안에서 Z를 선수끼리 섞은 뒤 같은 25개 폴드에서 처음부터 다시 학습해, 관계가 없을 때 나올 점수와 비교한다.
    """
    x_cols, y_cols, rows = list(d["X"].columns), list(Y_TARGETS), []
    for _, r in roles[roles["role"] != "표에만"].iterrows():
        a = pd.concat([d["info"][["combine_position", "sub_position"]], d["X"], d["Y"], d["Z"][r["z"]].rename("z")], axis=1)
        a = a[a["z"].notna() & a[y_cols].notna().all(axis=1)]
        a = a[a.groupby("sub_position")["z"].transform("size") >= 5]
        z = a["z"].to_numpy(float)
        for level, group in (("포지션 안", "combine_position"), ("하위 포지션 안", "sub_position")):
            pos, rng = a[group].to_numpy(), np.random.default_rng(seed)
            T = np.tile(z[:, None], (1, n_perm + 1))  # 0번 열은 실제 값, 나머지는 섞은 값
            for p in np.unique(pos):
                m = np.where(pos == p)[0]
                for c in range(1, n_perm + 1):
                    T[m, c] = z[rng.permutation(m)]
            for k, v in _arrow_scores(a, x_cols, y_cols, T, group, seed).items():
                score, null = v[:, 0].mean(), v[:, 1:].mean(axis=0)
                rows.append({"z": r["z"], "role": r["role"], "level": level, "n": len(a), "path": k, "r2": round(float(score), 4), "r2_std": round(float(v[:, 0].std()), 4),
                             "null_95": round(float(np.percentile(null, 95)), 4), "p_permutation": round(float((1 + (null >= score).sum()) / (n_perm + 1)), 4)})
    out = pd.DataFrame(rows)
    out["q_value"] = np.nan
    for level, g in out.groupby("level"):
        out.loc[g.index, "q_value"] = _bh_q(g["p_permutation"])
    return out


# =====================================================================
# [단계: 그림] (영문 라벨: 한글 폰트 없는 환경에서도 깨지지 않게)
# =====================================================================
def _save(fig, name: str, save: bool):
    if save:
        fig.savefig(config.fig_path(8, name), dpi=config.FIG_DPI)
    return fig


def plot_yz_map(yz: pd.DataFrame, save: bool = True):
    """Y → Z 상관 지도. 굵은 숫자는 다중비교를 보정해도 남는 관계(q < 0.05)다."""
    plt = _plt()
    d = yz[yz["role"] != "표에만"]
    zs, ys = list(dict.fromkeys(d["z"])), list(Y_TARGETS)
    r = d.pivot(index="z", columns="y", values="r_within_sub").loc[zs, ys].to_numpy()
    q = d.pivot(index="z", columns="y", values="q_value").loc[zs, ys].to_numpy()
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("d", [_ORANGE, "#ffffff", _BLUE])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.imshow(r, cmap=cmap, vmin=-0.5, vmax=0.5, aspect="auto")
    for i in range(len(zs)):
        for j in range(len(ys)):
            ax.text(j, i, f"{r[i, j]:+.2f}", ha="center", va="center", fontsize=11 if q[i, j] < 0.05 else 9,
                    fontweight="bold" if q[i, j] < 0.05 else "normal", color=_INK if q[i, j] < 0.05 else _MUTED)
    n = d.groupby("z")["n"].first()
    ax.set_xticks(range(len(ys)), [_TARGET_EN[y].replace(" (magnitude)", "") for y in ys])
    ax.set_yticks(range(len(zs)), [f"{_Z_EN[z]}, n = {n[z]}" for z in zs])
    ax.tick_params(length=0, colors=_INK, labelsize=9)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    fig.supxlabel("rank correlation within sub-position (bold: q < 0.05 after correcting for multiple comparisons)", fontsize=8, color=_MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return _save(fig, "yz_map", save)


def plot_arrows(arrows: pd.DataFrame, save: bool = True):
    """Z마다 세 경로의 교차검증 점수. 왼쪽은 포지션 안, 오른쪽은 하위 포지션 안. 채운 점은 순열검정 q < 0.05."""
    plt = _plt()
    zs = list(dict.fromkeys(arrows["z"]))
    n = arrows.groupby("z")["n"].first()
    paths = (("X→Z", _BLUE, "combine (X) to performance"), ("Y→Z", _ORANGE, "in-game movement (Y) to performance"), ("X→Ŷ→Z", _GREEN, "combine, through predicted movement"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True, sharey=True)
    for ax, level, title in zip(axes, ("포지션 안", "하위 포지션 안"), ("Within position (DL mixes EDGE and interior)", "Within sub-position")):
        for off, (k, color, _) in zip((-0.2, 0, 0.2), paths):
            d = arrows[(arrows["path"] == k) & (arrows["level"] == level)].set_index("z").loc[zs]
            for y, (_, r) in enumerate(d.iterrows()):
                ax.plot([0, r["r2"]], [y + off] * 2, color=color, lw=1.4)
                ax.plot(r["r2"], y + off, "o", ms=7, color=color, mfc=color if r["q_value"] < 0.05 else "white")
        ax.axvline(0, color=_INK, lw=1)
        ax.set_yticks(range(len(zs)), [f"{_Z_EN[z]}, n = {n[z]}" for z in zs])
        ax.set_title(title, fontsize=10, color=_INK, loc="left")
        _clean(ax)
    axes[0].invert_yaxis()
    fig.supxlabel("cross-validated R² (0 = no better than the group average; filled: q < 0.05 in a permutation test)", fontsize=8, color=_MUTED)
    fig.legend([plt.Line2D([], [], color=c, marker="o", lw=1.4) for _, c, _ in paths], [t for _, _, t in paths], loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    return _save(fig, "arrows", save)


# =====================================================================
# [단계: 저장] Stage 8 전체 실행
# =====================================================================
TABLE_NAMES = ("z_roles", "yz_correlation", "cross_game", "equal_plays", "arrows")


def run_stage8(save: bool = True) -> dict[str, pd.DataFrame]:
    """Stage 8 전체 실행과 표·그림 저장. Test는 쓰지 않는다. (약 1~3분)"""
    config.ensure_dirs()
    d = load_inputs()
    out = {"z_roles": z_roles(d)}
    out["yz_correlation"] = yz_correlation(d, out["z_roles"])
    out["cross_game"] = cross_game_correlation(d, out["z_roles"])
    out["equal_plays"] = equal_plays_check(d, out["z_roles"])
    out["arrows"] = compare_arrows(d, out["z_roles"])
    yz = out["yz_correlation"]
    print(f"[확인된 결과] Y → Z 상관 {int(yz['q_value'].notna().sum())}개 중 q < 0.05: {int((yz['q_value'] < 0.05).sum())}개")
    if save:
        for name in TABLE_NAMES:
            out[name].to_csv(config.TABLES_DIR / f"8_{name}.csv", index=False)
        plot_all(out, save=True)
        print(f"[확인된 결과] Stage 8 표 {len(TABLE_NAMES)}종 · 그림 2종 저장 -> reports/")
    return out


def plot_all(out: dict[str, pd.DataFrame], save: bool = False):
    plot_yz_map(out["yz_correlation"], save=save)
    plot_arrows(out["arrows"], save=save)


def load_or_run(force: bool = False) -> dict[str, pd.DataFrame]:
    """저장된 8_*.csv가 모두 있으면 읽고, 없거나 force=True면 전체를 다시 실행한다 (노트북용)."""
    paths = {n: config.TABLES_DIR / f"8_{n}.csv" for n in TABLE_NAMES}
    if force or not all(p.exists() for p in paths.values()):
        return run_stage8(save=True)
    print("[안내] 저장된 Stage 8 표를 읽었습니다. 다시 계산하려면 load_or_run(force=True) (약 1~3분)")
    return {n: pd.read_csv(p) for n, p in paths.items()}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_stage8(save=True)
