"""[컴바인 → 성과] Stage 15 — 종합 성과 점수를 여러 모델로 맞혀 보고, 튀는 선수의 영향을 확인한다.

계획서(project_plan2) Task 2·3-1의 모델 비교다. 규칙은 돌리기 전에 reports/eda.md 6.11(D55~D57)에 적었다.

- 후보: OLS, Ridge(기준), ElasticNet, Huber, Student-t, RBF-SVR, 얕은 트리 부스팅(깊이 2)
- 같은 선수, 같은 폴드, 같은 입력에서 포지션 평균을 뺀 값으로 학습한다. 설정은 학습 폴드 안의 5겹 교차검증으로만 고른다.
- 주 모델은 종합 점수에서 교차검증과 남은 연도 **둘 다** Ridge를 2·SE 넘게 이길 때만 바꾼다 (D56).
- 종합 점수는 0~1 백분위라 튀는 값이 없다. 강건 회귀의 효과는 실전 움직임 Y 5개에서 본다 (D57).

Train 선수만 쓴다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LinearRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.svm import SVR

from src import config
from src.features.game_targets import Y_TARGETS
from src.modeling import z_composite as zp
from src.modeling import z_link as zl
from src.modeling.regression import _BLUE, _GREEN, _INK, _MUTED, _ORANGE, _TARGET_EN, _clean, _plt

HUBER_EPSILON, T_DF, GB_DEPTH = 1.35, 4.0, 2
PENALTIES = np.logspace(-2, 3, 11)
MODELS = {"OLS": "Ordinary least squares", "Ridge": "Ridge (baseline)", "ElasticNet": "ElasticNet", "Huber": "Huber", "Student-t": "Student-t", "RBF-SVR": "SVR, RBF kernel", "얕은 트리 부스팅": "Boosted trees, depth 2"}
SLOPE_X = {"combine_weight": ("체중", 1, "Weight"), "tr40_smax_mean": ("40야드 최고속도", 1, "40-yd top speed"), "tr40_t10yd_mean": ("출발 후 10야드", -1, "10-yd burst"), "draft_age": ("나이", 1, "Age at draft")}
BOTH = "나이 + 컴바인"
N_BOOT, TRIM = 1000, 0.05


# =====================================================================
# [단계: 모델] Student-t 회귀와 후보 목록
# =====================================================================
class StudentTRegressor(BaseEstimator, RegressorMixin):
    """오차가 Student-t 분포를 따른다고 보는 회귀 (자유도 고정, L2 규제). 크게 벗어난 선수일수록 가중치가 줄어든다.

    EM으로 푼다: 가중치 w = (자유도 + 1) / (자유도 + 잔차² / 크기²) → 가중 Ridge → 크기 갱신을 반복한다.
    """

    def __init__(self, alpha: float = 0.0, df: float = T_DF, max_iter: int = 200, tol: float = 1e-6):
        self.alpha, self.df, self.max_iter, self.tol = alpha, df, max_iter, tol

    def fit(self, X, y):
        A, penalty = np.column_stack([np.ones(len(X)), X]), np.diag([0.0] + [self.alpha] * X.shape[1])
        w, b = np.ones(len(y)), np.zeros(A.shape[1])
        for _ in range(self.max_iter):
            new = np.linalg.solve(A.T @ (w[:, None] * A) + penalty, A.T @ (w * y))
            r = y - A @ new
            s2 = max(float((w * r**2).mean()), 1e-12)
            w = (self.df + 1) / (self.df + r**2 / s2)
            done, b = np.abs(new - b).max() < self.tol, new
            if done:
                break
        self.intercept_, self.coef_, self.weights_ = float(b[0]), b[1:], w
        return self

    def predict(self, X):
        return self.intercept_ + X @ self.coef_


def _search(est, grid: dict) -> GridSearchCV:
    return GridSearchCV(est, grid, cv=KFold(5, shuffle=True, random_state=config.SEED), scoring="neg_mean_squared_error")


def make_model(name: str):
    """이름 → 추정기. 입력은 표준화한 X와 표준편차 1로 맞춘 y다. Ridge는 Stage 11의 함수를 그대로 쓰므로 여기 없다."""
    return {
        "OLS": lambda: LinearRegression(),
        "ElasticNet": lambda: ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], n_alphas=50, cv=KFold(5, shuffle=True, random_state=config.SEED), max_iter=20000),
        "Huber": lambda: _search(HuberRegressor(epsilon=HUBER_EPSILON, max_iter=2000), {"alpha": PENALTIES}),
        "Student-t": lambda: _search(StudentTRegressor(), {"alpha": PENALTIES}),
        "RBF-SVR": lambda: _search(SVR(epsilon=0.1), {"C": [0.03, 0.1, 0.3, 1.0, 3.0], "gamma": [0.003, 0.01, 0.03, 0.1]}),
        "얕은 트리 부스팅": lambda: _search(GradientBoostingRegressor(max_depth=GB_DEPTH, learning_rate=0.05, subsample=0.7, min_samples_leaf=10, random_state=config.SEED), {"n_estimators": [20, 50, 100, 200]}),
    }[name]()


def fit_predict(X: np.ndarray, y: np.ndarray, X_new: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    """포지션 평균을 뺀 X, y로 학습해 새 선수를 예측한다."""
    m, s, sd, out = X.mean(axis=0), X.std(axis=0), y.std(), {}
    A, B = (X - m) / s, (X_new - m) / s
    for name in names:
        if name == "Ridge":
            out[name] = zl._ridge_predict(X, y[:, None], X_new)[:, 0]
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[name] = make_model(name).fit(A, y / sd).predict(B) * sd
    return out


# =====================================================================
# [단계: 비교] 5×5 교차검증과 남은 연도
# =====================================================================
def load_inputs() -> dict[str, object]:
    inputs = zl.load_inputs()
    train = inputs["train"]
    inputs["y"] = {t: train[t].astype(float).where(~train["low_exposure"].astype(bool)).to_numpy() for t in Y_TARGETS}
    return inputs | {"score": zp.CompositeScore(inputs)}


def _fold(inputs: dict, maker: zl.FoldMaker, target: str, tr: np.ndarray, va: np.ndarray, grouping: str = "position") -> dict[str, np.ndarray]:
    """한 폴드의 선수별 제곱 오차. '묶음 평균'은 컴바인과 나이를 쓰지 않은 값이다."""
    everyone = np.arange(len(inputs["score"].pos))
    y = inputs["score"](np.setdiff1d(everyone, va))["composite"] if target == "composite" else inputs["y"][target]
    g, X = maker(va, grouping)
    my, my_new = zl._group_center(y[tr][:, None], g[tr], g[va])
    mx, mx_new = zl._group_center(X[tr], g[tr], g[va])
    pred = fit_predict(X[tr] - mx, y[tr] - my[:, 0], X[va] - mx_new, list(MODELS))
    return {"총": (y[va] - y[tr].mean()) ** 2, "묶음 평균": (y[va] - my_new[:, 0]) ** 2} | {k: (y[va] - p - my_new[:, 0]) ** 2 for k, p in pred.items()}


def compare_models(inputs: dict, grouping: str = "position") -> pd.DataFrame:
    """맞힐 값 × 입력 × 검증 × 모델. grouping="archetype"이면 포지션 안의 유형 평균을 뺀다. 판정은 같은 폴드(남은 연도는 같은 선수)에서 Ridge와 짝지은 차이로 한다."""
    train = inputs["train"]
    jobs = [("composite", name, cols, kind) for name, cols in zp.INPUTS.items() for kind in ("cv", "year")] + [(t, BOTH, zp.INPUTS[BOTH], "cv") for t in Y_TARGETS]
    rows = []
    for target, label, cols, kind in jobs:
        use = np.arange(len(train)) if target == "composite" else np.flatnonzero(np.isfinite(inputs["y"][target]))
        maker = zl.FoldMaker(train, cols)
        parts = Parallel(n_jobs=-1)(delayed(_fold)(inputs, maker, target, a, b, grouping) for a, b in zp._splits(inputs, use, kind))
        sst, group = (sum(p[k].sum() for p in parts) for k in ("총", "묶음 평균"))
        for name in MODELS:
            if kind == "year":
                d = np.concatenate([p["Ridge"] - p[name] for p in parts]) / (sst / len(use))
                se = d.std(ddof=1) / np.sqrt(len(d))
            else:
                d = np.array([(p["Ridge"] - p[name]).mean() for p in parts]) / (sst / sum(len(p["총"]) for p in parts))
                se = zl.corrected_se(d)
            sse, delta = sum(p[name].sum() for p in parts), float(d.mean())
            rows.append({"target": target, "inputs": label, "check": kind, "model": name, "n": len(use), "r2_total": 1 - sse / sst, "r2_within": 1 - sse / group,
                         "delta": delta, "two_se": 2 * se, "verdict": "기준" if name == "Ridge" else "우위" if delta > 2 * se else "열위" if delta < -2 * se else "차이 없음"})
    return pd.DataFrame(rows).round(4)


def choose_main_model(models: pd.DataFrame) -> str:
    """D56: 종합 점수(나이 + 컴바인)에서 두 검증 모두 Ridge를 이긴 모델이 있으면 그중 1등, 없으면 Ridge."""
    d = models[(models["target"] == "composite") & (models["inputs"] == BOTH)].pivot(index="model", columns="check", values=["verdict", "r2_total"])
    win = d[(d["verdict"] == "우위").all(axis=1)]
    return "Ridge" if win.empty else win["r2_total"].astype(float).mean(axis=1).idxmax()


# =====================================================================
# [단계: 검증곡선] SVR의 gamma와 C (Lec5)
# =====================================================================
CURVE_C, CURVE_GAMMA = (0.1, 1.0, 10.0), np.logspace(-3, 1, 9)


def _curve_fold(X, y, X_new, y_new) -> list[dict]:
    m, s = X.mean(axis=0), X.std(axis=0)
    A, B, sd, rows = (X - m) / s, (X_new - m) / s, y.std(), []
    for C in CURVE_C:
        for g in CURVE_GAMMA:
            f = SVR(epsilon=0.1, C=C, gamma=g).fit(A, y / sd)
            rows.append({"C": C, "gamma": g, "train": 1 - ((y - f.predict(A) * sd) ** 2).sum() / (y**2).sum(), "validation": 1 - ((y_new - f.predict(B) * sd) ** 2).sum() / (y_new**2).sum()})
    return rows


def validation_curve(inputs: dict) -> pd.DataFrame:
    """종합 점수, 나이 + 컴바인. gamma가 크면 가까운 선수만 보는 구불구불한 곡선이 된다. 값은 포지션 평균 대비 R²다."""
    train, score, pos = inputs["train"], inputs["score"], inputs["score"].pos
    maker, everyone, jobs = zl.FoldMaker(train, zp.INPUTS[BOTH]), np.arange(len(train)), []
    for tr, va in zp._splits(inputs, everyone, "cv"):
        y, (_, X) = score(tr)["composite"], maker(va, "position")
        my, my_new = zl._group_center(y[tr][:, None], pos[tr], pos[va])
        mx, mx_new = zl._group_center(X[tr], pos[tr], pos[va])
        jobs.append((X[tr] - mx, y[tr] - my[:, 0], X[va] - mx_new, y[va] - my_new[:, 0]))
    d = pd.DataFrame([r for p in Parallel(n_jobs=-1)(delayed(_curve_fold)(*j) for j in jobs) for r in p])
    return d.groupby(["C", "gamma"]).agg(train=("train", "mean"), validation=("validation", "mean")).round(4).reset_index()


# =====================================================================
# [단계: 이상치] OLS · Huber · Student-t의 기울기
# =====================================================================
def _slope_data(inputs: dict, target: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """값이 모두 있는 선수의 X 4개와 Y. 포지션 평균을 빼고 표준화한다."""
    d = inputs["train"][["display_name", "sub_position", "combine_position", "g_n_plays"]].assign(y=inputs["y"][target], **{c: inputs["train"][c].astype(float) * s for c, (_, s, _) in SLOPE_X.items()})
    d = d.dropna(subset=["y", *SLOPE_X]).reset_index(drop=True)
    v = d[["y", *SLOPE_X]] - d.groupby("combine_position")[["y", *SLOPE_X]].transform("mean")
    v = v / v.std()
    return v[list(SLOPE_X)].to_numpy(), v["y"].to_numpy(), d


def _three_slopes(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS, Huber, Student-t, 그리고 가장 벗어난 5%를 뺀 OLS의 기울기 (4 × 피처 수)."""
    h = HuberRegressor(epsilon=HUBER_EPSILON, alpha=0.0, max_iter=2000).fit(X, y)
    r = np.abs(y - h.predict(X))
    keep = r <= np.quantile(r, 1 - TRIM)
    return np.array([LinearRegression().fit(X, y).coef_, h.coef_, StudentTRegressor().fit(X, y).coef_, LinearRegression().fit(X[keep], y[keep]).coef_])


def _boot(X, y, seed):
    i = np.random.default_rng(seed).integers(0, len(y), len(y))
    return _three_slopes(X[i], y[i])


def robust_slopes(inputs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """기울기와 95% 부트스트랩 구간, 그리고 강건 회귀가 가중치를 가장 많이 낮춘 선수."""
    rows, players = [], []
    for t in Y_TARGETS:
        X, y, d = _slope_data(inputs, t)
        est = _three_slopes(X, y)
        boot = np.array(Parallel(n_jobs=-1)(delayed(_boot)(X, y, config.SEED + b) for b in range(N_BOOT)))
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        gap_lo, gap_hi = np.percentile(boot - boot[:, :1], [2.5, 97.5], axis=0)
        for k, method in enumerate(("OLS", "Huber", "Student-t", "OLS (5% 제외)")):
            rows += [{"target": t, "feature": c, "n": len(y), "method": method, "slope": est[k, j], "low": lo[k, j], "high": hi[k, j], "minus_ols": est[k, j] - est[0, j],
                      "gap_low": gap_lo[k, j], "gap_high": gap_hi[k, j]} for j, c in enumerate(SLOPE_X)]
        m = StudentTRegressor().fit(X, y)
        r = y - m.predict(X)
        players.append(d[["display_name", "sub_position", "g_n_plays"]].assign(target=t, residual_sd=r / r.std(), weight=m.weights_ / m.weights_.max()).nsmallest(5, "weight"))
    return pd.DataFrame(rows).round(4), pd.concat(players, ignore_index=True).round(3)


# =====================================================================
# [단계: 그림] 보고서용 (영문 라벨)
# =====================================================================
def plot_models(tab: pd.DataFrame, save: bool = True):
    """종합 점수: 입력 세 가지 × 모델 7종의 R². 파란 점 = 교차검증, 주황 점 = 남은 연도."""
    plt = _plt()
    titles = {"나이만": "Age only", "컴바인만": "Combine only (9)", BOTH: "Age + combine (10)"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, sharex=True)
    for ax, (label, title) in zip(axes, titles.items()):
        d = tab[(tab["target"] == "composite") & (tab["inputs"] == label)]
        for kind, col, name, off in (("cv", _BLUE, "cross-validation", -0.12), ("year", _ORANGE, "held-out draft year", 0.12)):
            v = d[d["check"] == kind].set_index("model")["r2_total"].loc[list(MODELS)]
            ax.axvline(v["Ridge"], color=col, lw=0.9, ls="--")
            ax.scatter(v, np.arange(len(v)) + off, s=42, color=col, label=name, zorder=3)
        ax.axvline(0, color=_INK, lw=0.8)
        ax.set_title(title, fontsize=9, color=_INK, loc="left")
        ax.set_yticks(range(len(MODELS)), list(MODELS.values()), color=_INK)
        _clean(ax)
    axes[0].invert_yaxis()
    fig.supxlabel("R² for the composite score (dashed lines: Ridge)", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    if save:
        fig.savefig(config.fig_path(15, "models"), dpi=config.FIG_DPI)
    return fig


def plot_validation_curve(tab: pd.DataFrame, save: bool = True, y_min: float = -0.6):
    plt = _plt()
    fig, axes = plt.subplots(1, len(CURVE_C), figsize=(11, 3.1), sharey=True)
    for ax, (C, d) in zip(axes, tab.groupby("C")):
        for col, color, name in (("train", _ORANGE, "training score"), ("validation", _BLUE, "validation score")):
            ax.plot(d["gamma"], d[col].clip(lower=y_min), color=color, lw=2, marker="o", ms=5, label=name)
        ax.set_xscale("log")
        ax.axhline(0, color=_MUTED, lw=0.8)
        ax.set_title(f"C = {C:g}", fontsize=9, color=_INK, loc="left")
        _clean(ax, "y")
    axes[0].set_ylabel("R² over position mean", fontsize=8, color=_MUTED)
    fig.supxlabel("gamma (larger = each player only looks at close neighbours)", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.91))
    if save:
        fig.savefig(config.fig_path(15, "validation_curve"), dpi=config.FIG_DPI)
    return fig


def plot_robust_slopes(tab: pd.DataFrame, save: bool = True):
    plt = _plt()
    style = {"OLS": _MUTED, "Huber": _BLUE, "Student-t": _GREEN, "OLS (5% 제외)": _ORANGE}
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.5), sharey=True, sharex=True)
    for ax, t in zip(axes, Y_TARGETS):
        for k, (m, col) in enumerate(style.items()):
            d = tab[(tab["target"] == t) & (tab["method"] == m)].reset_index(drop=True)
            y = d.index + (k - 1.5) * 0.18
            ax.errorbar(d["slope"], y, xerr=[d["slope"] - d["low"], d["high"] - d["slope"]], fmt="o", ms=5, color=col, elinewidth=1.1, label=m.replace("5% 제외", "top 5% removed"))
        ax.axvline(0, color=_INK, lw=0.8)
        ax.set_yticks(range(len(SLOPE_X)), [v[2] for v in SLOPE_X.values()], color=_INK)
        ax.set_title(_TARGET_EN[t], fontsize=9, color=_INK, loc="left")
        _clean(ax)
    axes[0].invert_yaxis()
    fig.supxlabel("standardized slope within position (bars: 95% bootstrap interval)", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.91))
    if save:
        fig.savefig(config.fig_path(15, "robust_slopes"), dpi=config.FIG_DPI)
    return fig


TABLES = ("models", "models_by_type", "validation_curve", "robust_slopes", "downweighted")


def run_model_compare(save: bool = True) -> dict[str, object]:
    """모델 비교, 검증곡선, 강건 회귀를 실행한다."""
    config.ensure_dirs()
    out = dict(load_inputs())
    out["models"] = compare_models(out)
    print(f"[확인된 결과] 주 모델 (D56): {choose_main_model(out['models'])}", flush=True)
    out["models_by_type"] = compare_models(out, "archetype")      # 포지션 안의 유형으로 묶어도 같은 결론인지 확인 (eda.md 6.13)
    out["validation_curve"] = validation_curve(out)
    out["robust_slopes"], out["downweighted"] = robust_slopes(out)
    if save:
        for name in TABLES:
            out[name].to_csv(config.TABLES_DIR / f"15_{name}.csv", index=False)
        plot_models(out["models"])
        plot_validation_curve(out["validation_curve"])
        plot_robust_slopes(out["robust_slopes"])
    return out


def load_or_run(force: bool = False) -> dict[str, object]:
    """저장된 표가 모두 있으면 불러오고, 없거나 force=True면 다시 계산한다."""
    paths = {name: config.TABLES_DIR / f"15_{name}.csv" for name in TABLES}
    if force or not all(p.exists() for p in paths.values()):
        return run_model_compare(save=True)
    return load_inputs() | {name: pd.read_csv(p) for name, p in paths.items()}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_model_compare()
