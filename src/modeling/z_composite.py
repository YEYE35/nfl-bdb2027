"""[컴바인+경기 통합] 종합 성과 점수로 다시 본 X → Z (Stage 13, 수정된 분석).

Stage 12까지의 Z(루키 스냅)를 본 뒤 정의를 바꾼 분석이다. 바꾼 이유와 규칙은 돌리기 전에 reports/eda.md 6.9(D41~D47)에 적었다.

- 기용 점수 : 루키 스냅 · 연평균 선발 비율 · 시즌당 통산 스냅의 백분위 평균 (같은 포지션, 같은 드래프트 연도 안)
- 효율 점수 : 역할별 KPI(상황 보정본)의 백분위 평균 (포지션 안). 기록이 부족한 선수와 DB는 0.5
- 종합 점수 : 두 점수의 평균을 포지션 안 백분위로 바꾼 값. 좋은 선수 = 포지션 안 상위 1/3

묶음 평균 + 컴바인 Ridge 모델과 폴드별 전처리는 Stage 11(`z_link.py`)의 것을 그대로 쓴다. 결측은 묶음과 무관하게 채운다(D48).
Test 선수는 쓰지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from src import config
from src.features import z_candidates as zc
from src.modeling import z_link as zl

USAGE = ["rookie_snaps_reg", "career_start_rate", "career_snaps_per_season"]
N_PERM = 2000
MIN_COHORT = 5                    # 학습 선수가 이보다 적은 (포지션 × 연도)는 같은 포지션 학습 선수 전체(in_pos & is_fit)로 백분위를 매긴다
GROUPS = ("position", "archetype", "weight2")      # 아키타입 = 포지션 안의 유형, weight2 = 포지션 안을 체중만으로 나눈 기준선 (D71·D73)
TARGETS = {"composite": "종합 성과 점수 (새 Z)", "top_third": "종합 점수 상위 1/3", "usage": "기용 점수만 (해석용)", "efficiency": "효율 점수만 (해석용)"}


# =====================================================================
# [데이터: 경기 단독] [단계: 타깃 생성] 종합 성과 점수
# =====================================================================
def career_snaps_per_season(train: pd.DataFrame) -> pd.Series:
    """드래프트 이후 공격 + 수비 스냅을 시즌 수로 나눈 값. 공식 통산 기록이라 WR·TE의 런 플레이도 들어 있다."""
    c = pd.read_csv(config.RAW_FILES["player_career_successes"]).set_index("nfl_id").reindex(train["nfl_id"])
    seasons = zc.LAST_SEASON - train["draft_year"].to_numpy() + 1
    return pd.Series((c["career_offensive_snaps"] + c["career_defensive_snaps"]).to_numpy() / seasons, index=train.index)


def _percentile(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """기준 선수(ref)의 분포에서 x가 있는 자리 (0~1, 같은 값은 가운데). 값이 없으면 NaN."""
    r = np.sort(ref[np.isfinite(ref)])
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if len(r):
        out[ok] = (np.searchsorted(r, x[ok], "left") + np.searchsorted(r, x[ok], "right")) / (2 * len(r))
    return out


class CompositeScore:
    """선수별 원자료를 들고 있다가, 학습 선수가 정해지면 그 선수들을 기준으로 점수를 만든다 (D44)."""

    def __init__(self, inputs: dict):
        train, z = inputs["train"], inputs["z"]
        self.pos, self.year = train["combine_position"].to_numpy(), train["draft_year"].to_numpy()
        raw = z.assign(career_snaps_per_season=career_snaps_per_season(train))
        self.usage = raw[USAGE].to_numpy(float)
        passed = inputs["passed"]
        kpi = passed[(passed["use"] == "역할") & (passed["family"] == "Z-2")]
        better = zc.z_catalog().set_index("column")["better"]
        self.kpi_names = list(kpi["column"])
        self.kpi = np.column_stack([z[c].to_numpy(float) * better[c] for c in self.kpi_names])
        self.has_kpi = np.isfinite(self.kpi).any(axis=1)

    def __call__(self, fit: np.ndarray) -> dict[str, np.ndarray]:
        n = len(self.pos)
        is_fit = np.zeros(n, dtype=bool)
        is_fit[fit] = True
        usage, kpi = np.full(self.usage.shape, np.nan), np.full(self.kpi.shape, np.nan)
        for p in np.unique(self.pos):
            in_pos = self.pos == p
            pos_fit = in_pos & is_fit
            fallback_ref = pos_fit if pos_fit.any() else is_fit
            for y in np.unique(self.year):
                cell = in_pos & (self.year == y)
                cell_fit = cell & is_fit
                # 1) 충분한 학습 표본(>=5): 동일 (포지션×연도) 학습 분포
                # 2) LOGO 미관측 연도(cell_fit == 0): 학습 선수가 전혀 없으므로 평가 연도 내부 코호트 백분위 유지(학습 누수 0)
                # 3) CV/Test 소규모 셀(0 < cell_fit < 5): 검증·테스트 혼입 차단을 위해 동일 포지션 학습 분포로 대체
                if cell_fit.sum() >= MIN_COHORT:
                    ref = cell_fit
                elif cell_fit.sum() == 0:
                    ref = cell
                else:
                    ref = fallback_ref
                for k in range(usage.shape[1]):
                    usage[cell, k] = _percentile(self.usage[cell, k], self.usage[ref, k])
            for k in range(kpi.shape[1]):
                kpi[in_pos, k] = _percentile(self.kpi[in_pos, k], self.kpi[fallback_ref, k])
        a = usage.mean(axis=1)
        with np.errstate(invalid="ignore"):
            count = np.isfinite(kpi).sum(axis=1)
            b = np.where(count > 0, np.nansum(kpi, axis=1) / np.maximum(count, 1), np.nan)
        both = (a + np.where(np.isfinite(b), b, 0.5)) / 2
        total, top = np.full(n, np.nan), np.full(n, np.nan)
        for p in np.unique(self.pos):
            in_pos = self.pos == p
            total[in_pos] = _percentile(both[in_pos], both[in_pos & is_fit])
            top[in_pos] = both[in_pos] >= np.quantile(both[in_pos & is_fit], 1 - config.STARTER_TOP_FRACTION)
        return {"composite": total, "top_third": top, "usage": a, "efficiency": b}


# =====================================================================
# [단계: 채점] 5×5 교차검증과 남은 연도
# =====================================================================
def _splits(inputs: dict, use: np.ndarray, kind: str) -> list[tuple[np.ndarray, np.ndarray]]:
    pos, year = inputs["train"]["combine_position"].to_numpy(), inputs["train"]["draft_year"].to_numpy()
    if kind == "year":
        return [(use[year[use] != y], use[year[use] == y]) for y in np.unique(year)]
    cv = RepeatedStratifiedKFold(n_splits=config.CV_N_SPLITS, n_repeats=config.CV_N_REPEATS, random_state=config.SEED)
    return [(use[i], use[j]) for i, j in cv.split(use, pos[use])]


def _permutations(group: np.ndarray, use: np.ndarray, n_perm: int) -> np.ndarray:
    """첫 열은 그대로, 나머지 열은 `use` 선수를 묶음 안에서 뒤섞은 번호."""
    P = np.repeat(np.arange(len(group))[:, None], n_perm + 1, axis=1)
    P[use] = use[zl.permute_within(np.arange(len(use)).astype(float), group[use], n_perm).astype(int)]
    return P


def evaluate(inputs: dict, score: CompositeScore, target: str, grouping: str, maker: zl.FoldMaker, kind: str, full_group: np.ndarray, n_perm: int = N_PERM) -> dict:
    """한 점수 × 한 묶음. Stage 11의 `evaluate`와 같은 계산이고, 점수만 폴드마다 학습 선수로 다시 만든다."""
    everyone = np.arange(len(score.pos))
    use = everyone[score.has_kpi] if target == "efficiency" else everyone
    P = _permutations(full_group, use, n_perm)
    sse = sse_g = sst = 0.0
    folds, held_errors, same, by_fold = [], [], [], []
    for i, j in _splits(inputs, use, kind):
        pool = np.setdiff1d(everyone, j)
        y = score(pool)[target]
        Y = y[P]
        g, X = maker(j, grouping)
        my, my_new = zl._group_center(Y[i], g[i], g[j])
        mx, mx_new = zl._group_center(X[i], g[i], g[j])
        pred = my_new + zl._ridge_predict(X[i] - mx, Y[i] - my, X[j] - mx_new)
        e, eg, et = (Y[j] - pred) ** 2, (Y[j] - my_new) ** 2, (Y[j] - Y[i].mean(axis=0)) ** 2
        sse, sse_g, sst = sse + e.sum(axis=0), sse_g + eg.sum(axis=0), sst + et.sum(axis=0)
        folds.append(e[:, 0].mean())
        held_errors.append(e[:, 0])
        by_fold.append(1 - e[:, 0].sum() / eg[:, 0].sum())
        a, b = (pd.Series(v) - pd.Series(v).groupby(score.pos[j]).transform("mean") for v in (pred[:, 0], Y[j, 0]))
        same.append((a @ b, a @ a, b @ b))
    within = 1 - sse / sse_g
    n_scored = len(use) * (1 if kind == "year" else config.CV_N_REPEATS)
    ab, aa, bb = np.array(same).sum(axis=0)
    return {"n": len(use), "r2_group": 1 - sse_g[0] / sst[0], "r2_within": within[0], "p_value": (1 + (within[1:] >= within[0]).sum()) / (1 + n_perm), "r2_total": 1 - sse[0] / sst[0],
            "r_same_position": ab / np.sqrt(aa * bb), "fold_error": np.array(folds) / (sst[0] / n_scored), "player_error": np.concatenate(held_errors) / (sst[0] / n_scored), "by_fold": by_fold}


def _verdict(a: dict, b: dict, kind: str, name_b: str, name_a: str = "아키타입") -> tuple[float, float, str]:
    """전체 R²의 차이(a - b)와 SE. 교차검증은 Nadeau–Bengio 보정, 남은 연도는 선수별 오차 차이로 구한다."""
    if kind == "year":
        d = b["player_error"] - a["player_error"]
        se = d.std(ddof=1) / np.sqrt(len(d))
    else:
        d = b["fold_error"] - a["fold_error"]
        se = zl.corrected_se(d)
    return d.mean(), se, name_a if d.mean() > 2 * se else name_b if d.mean() < -2 * se else "차이 없음"


def run_one(inputs: dict, score: CompositeScore, x_cols: list[str], fill: str, targets: list[str], n_perm: int = N_PERM) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(점수 × 검증 × 묶음) 표와 묶음 비교 표."""
    train = inputs["train"]
    maker = zl.FoldMaker(train, x_cols, fill)
    full = {"position": score.pos, "archetype": inputs["labels"].to_numpy(), "weight2": zl._group_labels(train, np.arange(len(train)), "weight2")}
    long, pairs = [], []
    for target in targets:
        for kind in ("cv", "year"):
            res = {g: evaluate(inputs, score, target, g, maker, kind, full[g], n_perm) for g in GROUPS}
            for g, r in res.items():
                row = {"target": target, "check": kind, "grouping": g, **{k: r[k] for k in ("n", "r2_group", "r2_within", "p_value", "r2_total", "r_same_position")}}
                if kind == "year":
                    row |= {f"r2_within_{y}": v for y, v in zip(np.unique(score.year), r["by_fold"])}
                long.append(row)
            for other, name in (("position", "포지션"), ("weight2", "체중 묶음")):
                d, se, v = _verdict(res["archetype"], res[other], kind, name)
                pairs.append({"target": target, "check": kind, "versus": name, "delta": d, "two_se": 2 * se, "better": v})
    return pd.DataFrame(long).round(4), pd.DataFrame(pairs).round(4)


# 5단계의 입력 세 가지 (D49). 항상 셋을 나란히 보고한다
INPUTS = {"나이만": zl.X_AGE, "컴바인만": zl.X_MAIN, "나이 + 컴바인": zl.X_AGE + zl.X_MAIN}


def compare_inputs(inputs: dict, score: CompositeScore, targets: tuple[str, ...] = ("composite", "top_third"), n_perm: int = N_PERM) -> tuple[pd.DataFrame, pd.DataFrame]:
    """나이만 / 컴바인만 / 나이 + 컴바인. 컴바인이 보태는 몫은 "나이 + 컴바인"에서 "나이만"을 뺀 값이다 (D49)."""
    train = inputs["train"]
    full = {"position": score.pos, "archetype": inputs["labels"].to_numpy(), "weight2": zl._group_labels(train, np.arange(len(train)), "weight2")}
    makers = {name: zl.FoldMaker(train, cols) for name, cols in INPUTS.items()}
    long, pairs = [], []
    for target in targets:
        for kind in ("cv", "year"):
            for g in GROUPS:
                res = {name: evaluate(inputs, score, target, g, m, kind, full[g], n_perm) for name, m in makers.items()}
                for name, r in res.items():
                    long.append({"target": target, "check": kind, "grouping": g, "inputs": name, **{k: r[k] for k in ("n", "r2_group", "r2_within", "p_value", "r2_total", "r_same_position")}})
                for base, adds in (("나이만", "컴바인이 보태는 몫"), ("컴바인만", "나이가 보태는 몫")):
                    d, se, v = _verdict(res["나이 + 컴바인"], res[base], kind, base, "나이 + 컴바인")
                    pairs.append({"target": target, "check": kind, "grouping": g, "question": adds, "versus": base, "delta": d, "two_se": 2 * se, "better": v})
    return pd.DataFrame(long).round(4), pd.DataFrame(pairs).round(4)


def check_score_ignores_held_out(score: CompositeScore, seed: int = config.SEED) -> bool:
    """채점할 선수의 기록을 뒤섞어도 학습 선수의 점수가 그대로인지 확인한다 (D44)."""
    import copy

    n = len(score.pos)
    rng = np.random.default_rng(seed)
    held = rng.choice(n, n // 5, replace=False)
    fit = np.setdiff1d(np.arange(n), held)
    other = copy.deepcopy(score)
    other.usage[held] = other.usage[rng.permutation(held)] * 3 + 7
    other.kpi[held] = other.kpi[rng.permutation(held)] * 3 + 7
    a, b = score(fit), other(fit)
    return all(np.allclose(a[k][fit], b[k][fit], equal_nan=True) for k in a)


TABLES = ("long", "pairs", "long_core", "pairs_core", "long_group", "pairs_group", "inputs", "input_pairs", "score_check")


def run_z_composite(save: bool = True, n_perm: int = N_PERM) -> dict[str, object]:
    config.ensure_dirs()
    inputs = zl.load_inputs()
    score = CompositeScore(inputs)
    out = inputs | {"score": score}
    out["long"], out["pairs"] = run_one(inputs, score, zl.X_MAIN, "regression", list(TARGETS), n_perm)
    out["long_core"], out["pairs_core"] = run_one(inputs, score, zl.X_CORE, "regression", ["composite"], n_perm)
    out["long_group"], out["pairs_group"] = run_one(inputs, score, zl.X_MAIN, "group", ["composite"], n_perm)
    out["inputs"], out["input_pairs"] = compare_inputs(inputs, score, n_perm=n_perm)
    s = pd.DataFrame(score(np.arange(len(score.pos)))).assign(nfl_id=inputs["train"]["nfl_id"], position=score.pos, has_kpi=score.has_kpi)
    out["score_check"] = s.groupby("position").agg(n=("composite", "size"), with_kpi=("has_kpi", "sum"), usage_mean=("usage", "mean"), composite_mean=("composite", "mean"), top_third=("top_third", "mean")).round(3).reset_index()
    if save:
        for name in TABLES:
            out[name].to_csv(config.TABLES_DIR / f"13_{name}.csv", index=False)
        s.to_parquet(config.PROCESSED_DIR / "z_composite_train.parquet", index=False)
    return out


def load_or_run(force: bool = False) -> dict[str, object]:
    """저장된 표가 모두 있으면 불러오고, 없거나 force=True면 다시 계산한다."""
    paths = {name: config.TABLES_DIR / f"13_{name}.csv" for name in TABLES}
    if force or not all(p.exists() for p in paths.values()):
        return run_z_composite(save=True)
    inputs = zl.load_inputs()
    return inputs | {"score": CompositeScore(inputs)} | {name: pd.read_csv(p) for name, p in paths.items()}


if __name__ == "__main__":
    run_z_composite()
