"""[컴바인 → 경기 · 성과] Stage 17 — 1D-CNN 대조 실험: 40야드 속도 곡선을 그대로 넣으면 더 잘 맞히는가.

계획서(project_plan2) Task 4이며 본 흐름과 분리된 실험이다. 규칙은 돌리기 전에 reports/eda.md 6.11(D64·D65)에 적었다.

질문. 사람이 만든 물리 피처 대신, 1D-CNN이 10Hz 속도 곡선에서 직접 특징을 배우게 하면 나아지는가?
예상은 "몇백 명으로는 과적합한다"이다. 규제가 없는 것, 있는 것, 규제에 시계열 증강까지 더한 것을 함께 돌려
실패가 규제를 안 건 탓인지도 본다.

입력: Stage 2 `combine_forty_curves`(출발 기준점을 맞춘 50점 속도 곡선) + Stage 4 `master_player_table`(Train만)
산출: reports/tables/17_*.csv, reports/figures/17_*.png. 다시 계산할 때만 PyTorch가 필요하다 (`pip install torch==2.6.0`, CPU로 충분).

- 40야드 곡선이 있는 선수만 쓰고, 비교 모델(물리 피처 4개의 Ridge·SVR)도 **같은 선수·같은 폴드**로 다시 잰다.
- 입력과 타깃에서 포지션 평균을 뺀다. 평균과 표준편차는 학습 폴드에서만 구한다.
- 40야드를 두 번 뛴 선수는 두 곡선을 모두 학습에 쓰되, 폴드는 선수 단위로 나눈다. 예측은 선수별로 평균한다.
- 조기 종료에 쓰는 검증 선수는 학습 폴드에서 20%를 떼어 낸다. 바깥 검증 폴드는 채점에만 쓴다.
- 증강은 학습 곡선에만 한다: 시간축을 ±3% 늘이거나 줄이고 센서 수준의 작은 잡음을 더한다. 속도 곡선이라 좌우 반전은 값이 그대로다.
- 구조와 설정은 하나로 정하고 튜닝하지 않았다. CNN 점수는 시작값(seed) 3개의 예측을 평균한 것이다.
"""
from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src import config
from src.features.preprocessing import _within_group_r2
from src.modeling import regression as reg
from src.modeling import z_composite as zp
from src.modeling import z_link as zl

SEEDS = (0, 1, 2)
FRACS = (0.3, 0.45, 0.6, 0.8, 1.0)
PHYS = ["tr40_smax_mean", "tr40_fv_vmax", "tr40_fv_tau", "tr40_a_pos_mean"]
MODELS = {  # 이름 → 그림 라벨
    "물리 피처 4개 + Ridge": "Ridge, 4 physics features",
    "물리 피처 4개 + SVR": "SVR (RBF), 4 physics features",
    "곡선 50점 + Ridge": "Ridge, raw 50-point curve",
    "1D-CNN (규제 없음)": "1D-CNN, no regularization",
    "1D-CNN (규제 있음)": "1D-CNN, regularized",
    "1D-CNN (규제 + 증강)": "1D-CNN, regularized + augmented",
}
CNN_SETTINGS = {"1D-CNN (규제 없음)": dict(dropout=0.0, weight_decay=0.0, early_stop=False), "1D-CNN (규제 있음)": dict(dropout=0.4, weight_decay=1e-2, early_stop=True),
                "1D-CNN (규제 + 증강)": dict(dropout=0.4, weight_decay=1e-2, early_stop=True, augment=True)}
TARGETS = {reg.PRIMARY_TARGET: "경기 최고속도", "composite": "종합 성과 점수"}
WARP, JITTER = 0.03, 0.05       # 시간축 ±3%, 표준화한 값 기준 잡음의 크기


def _map(fn, jobs: list[tuple]) -> list:
    return Parallel(n_jobs=-1)(delayed(fn)(*j) for j in jobs)


# =====================================================================
# [단계: 데이터] 곡선 텐서
# =====================================================================
def load_inputs(target: str) -> tuple[pd.DataFrame, pd.DataFrame, zp.CompositeScore]:
    """(평가 선수 표, 곡선 표, 종합 점수). `row`는 Train 표에서의 자리다. 곡선은 선수마다 1~2개다."""
    inputs = zl.load_inputs()
    train_df = inputs["train"].assign(row=np.arange(len(inputs["train"])))
    curves = pd.read_parquet(config.PROCESSED_FILES["combine_forty_curves"])
    sub = train_df if target == "composite" else reg.eval_sample(train_df, target)
    sub = sub[sub["nfl_id"].isin(curves["nfl_id"])].reset_index(drop=True)
    cols = [c for c in curves if c.startswith("s_t")]
    return sub, curves[curves["nfl_id"].isin(sub["nfl_id"])][["nfl_id"] + cols].reset_index(drop=True), zp.CompositeScore(inputs)


def _target(sub: pd.DataFrame, score: zp.CompositeScore, target: str, held: np.ndarray) -> np.ndarray:
    """종합 점수는 채점할 선수를 뺀 Train으로만 기준을 정한다."""
    if target != "composite":
        return sub[target].to_numpy(float)
    pool = np.setdiff1d(np.arange(len(score.pos)), sub["row"].to_numpy()[held])
    return score(pool)["composite"][sub["row"].to_numpy()]


def _channels(curves: pd.DataFrame) -> np.ndarray:
    """(곡선 수, 2채널, 50점): 속도와 그 변화율(가속도)."""
    s = curves.drop(columns="nfl_id").to_numpy(float)
    return np.stack([s, np.gradient(s, config.FORTY_CURVE_SECONDS / config.FORTY_CURVE_POINTS, axis=1)], axis=1)


def _centered(tr: pd.DataFrame, frame: pd.DataFrame, V_tr: np.ndarray, V: np.ndarray) -> np.ndarray:
    """학습 선수의 포지션 평균을 뺀다."""
    mu = {p: V_tr[(tr["combine_position"] == p).to_numpy()].mean(axis=0) for p in tr["combine_position"].unique()}
    return V - np.stack([mu[p] for p in frame["combine_position"]])


# =====================================================================
# [단계: 모델] 작은 1D-CNN
# =====================================================================
def _network(dropout: float):
    """합성곱 2층(필터 16개, 폭 5) → 시간 평균 → 선형. 파라미터 약 1,500개."""
    from torch import nn
    return nn.Sequential(
        nn.Conv1d(2, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(16, 16, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(5), nn.Flatten(), nn.Dropout(dropout), nn.Linear(80, 1),
    )


def _augment(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """곡선마다 시간축을 ±3% 안에서 늘이거나 줄이고 작은 잡음을 더한다.

    시간 워핑(t -> k*t) 시 속도 채널 s(kt)의 시간 미분인 가속도 채널(1번)에는 연쇄법칙 배율 k를 곱해 물리 정합성을 유지한다.
    """
    n, c, t = X.shape
    grid, out = np.arange(t), np.empty_like(X)
    for i, k in enumerate(1 + rng.uniform(-WARP, WARP, n)):
        t_warp = np.clip(grid * k, 0, t - 1)
        out[i, 0] = np.interp(t_warp, grid, X[i, 0])
        if c > 1:
            out[i, 1] = k * np.interp(t_warp, grid, X[i, 1])
        for j in range(2, c):
            out[i, j] = np.interp(t_warp, grid, X[i, j])
    return out + rng.normal(0, JITTER, X.shape)


def fit_cnn(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int, dropout: float, weight_decay: float, early_stop: bool, augment: bool = False, epochs: int = 300, patience: int = 30):
    """Adam, 배치 32. early_stop이면 학습 선수의 20%로 멈출 시점을 정하고 그때의 가중치를 쓴다."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng, ids = np.random.default_rng(seed), np.unique(groups)
    hold = np.isin(groups, rng.choice(ids, max(1, len(ids) // 5), replace=False)) if early_stop else np.zeros(len(y), bool)
    T = lambda v: torch.tensor(v, dtype=torch.float32)
    X_fit, y_fit, X_hold, y_hold = T(X[~hold]), T(y[~hold])[:, None], T(X[hold]), T(y[hold])[:, None]
    net = _network(dropout)
    opt, loss = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay), torch.nn.MSELoss()
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for i in np.array_split(rng.permutation(len(y_fit)), max(1, len(y_fit) // 32)):
            opt.zero_grad()
            x = _augment(X[~hold][i], rng) if augment else X_fit[i]
            loss(net(T(x) if augment else x), y_fit[i]).backward()
            opt.step()
        if early_stop:
            net.eval()
            with torch.no_grad():
                v = float(loss(net(X_hold), y_hold))
            if v < best:
                best, state, wait = v, {k: p.clone() for k, p in net.state_dict().items()}, 0
            elif (wait := wait + 1) >= patience:
                break
    if state is not None:
        net.load_state_dict(state)
    net.eval()

    def predict(V: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(T(V)).numpy().ravel()
    return predict


# =====================================================================
# [단계: 학습·예측] 폴드 하나
# =====================================================================
def _fit_predict(sub: pd.DataFrame, curves: pd.DataFrame, y_all: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """모델 이름 → (학습 선수 예측, 검증 선수 예측). 타깃 단위로 돌려준다."""
    tr, va = sub.iloc[a].reset_index(drop=True), sub.iloc[b].reset_index(drop=True)
    y = y_all[a]
    mu, mu_va = reg._group_mean(tr, y, [tr, va], "combine_position")
    sd = (y - mu).std()
    out = {}

    P, Q = (d[PHYS].astype(float).to_numpy() for d in (tr, va))
    med = np.nanmedian(P, axis=0)
    P, Q = np.where(np.isnan(P), med, P), np.where(np.isnan(Q), med, Q)
    X, V = _centered(tr, tr, P, P), _centered(tr, va, P, Q)
    sc = StandardScaler().fit(X)
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(sc.transform(X), y - mu)
    out["물리 피처 4개 + Ridge"] = (m.predict(sc.transform(X)) + mu, m.predict(sc.transform(V)) + mu_va)

    svr = GridSearchCV(SVR(epsilon=0.1), {"C": [0.1, 0.3, 1.0, 3.0], "gamma": [0.01, 0.03, 0.1, 0.3]}, cv=KFold(5, shuffle=True, random_state=config.SEED), scoring="neg_mean_squared_error").fit(sc.transform(X), (y - mu) / sd)
    out["물리 피처 4개 + SVR"] = (svr.predict(sc.transform(X)) * sd + mu, svr.predict(sc.transform(V)) * sd + mu_va)

    C = _channels(curves)
    idx = {i: np.where(curves["nfl_id"].to_numpy() == i)[0] for i in sub["nfl_id"]}
    rows = {k: (np.concatenate([idx[i] for i in d["nfl_id"]]), np.repeat(np.arange(len(d)), [len(idx[i]) for i in d["nfl_id"]])) for k, d in (("tr", tr), ("va", va))}
    (i_tr, g_tr), (i_va, g_va) = rows["tr"], rows["va"]
    C_tr = _centered(tr.iloc[g_tr], tr.iloc[g_tr], C[i_tr], C[i_tr])
    C_va = _centered(tr.iloc[g_tr], va.iloc[g_va], C[i_tr], C[i_va])
    scale = C_tr.std(axis=(0, 2), keepdims=True)
    C_tr, C_va, r = C_tr / scale, C_va / scale, ((y - mu) / sd)[g_tr]
    by_player = lambda p, g, n: np.bincount(g, weights=p, minlength=n) / np.bincount(g, minlength=n)

    F_tr, F_va = C_tr[:, 0], C_va[:, 0]
    # 동일 선수의 1·2차 40야드 시도가 내부 검증에 섞이지 않도록 선수 단위 GroupKFold로 alpha를 선택한다
    gkf = list(GroupKFold(n_splits=min(5, len(np.unique(g_tr)))).split(F_tr, r, groups=g_tr))
    m = RidgeCV(alphas=np.logspace(-1, 6, 29), cv=gkf).fit(F_tr, r)
    out["곡선 50점 + Ridge"] = (by_player(m.predict(F_tr), g_tr, len(tr)) * sd + mu, by_player(m.predict(F_va), g_va, len(va)) * sd + mu_va)
    for name, kw in CNN_SETTINGS.items():
        nets = [fit_cnn(C_tr, r, g_tr, s, **kw) for s in SEEDS]
        p_tr, p_va = (np.mean([f(c) for f in nets], axis=0) for c in (C_tr, C_va))
        out[name] = (by_player(p_tr, g_tr, len(tr)) * sd + mu, by_player(p_va, g_va, len(va)) * sd + mu_va)
    return out


def _cv_fold(sub: pd.DataFrame, curves: pd.DataFrame, score: zp.CompositeScore, target: str, i: int, frac: float) -> dict[str, dict]:
    a, b = reg.make_folds(sub)[i]
    y, pos = _target(sub, score, target, b), sub["combine_position"].to_numpy()
    if frac < 1:
        a, _ = train_test_split(a, train_size=frac, random_state=i, stratify=pos[a])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = _fit_predict(sub, curves, y, a, b)
    return {k: {"train": _within_group_r2(y[a], p, pos[a]), "r2_within_pos": _within_group_r2(y[b], q, pos[b]), "n_train": len(a)} for k, (p, q) in pred.items()}


# =====================================================================
# [단계: 실험]
# =====================================================================
def exp_models() -> pd.DataFrame:
    """모델 6개를 25개 폴드에서 비교한다. 기준은 물리 피처 + Ridge. `gap`은 학습 점수 - 검증 점수다."""
    tabs, base = [], "물리 피처 4개 + Ridge"
    for t in TARGETS:
        sub, curves, score = load_inputs(t)
        parts = _map(_cv_fold, [(sub, curves, score, t, i, 1.0) for i in range(25)])
        res = {k: {"r2_within_pos_folds": np.array([p[k]["r2_within_pos"] for p in parts]), "train_folds": np.array([p[k]["train"] for p in parts])} for k in MODELS}
        d = reg._delta_columns(res, base, "r2_within_pos_folds")
        tabs.append(pd.DataFrame([{"target": t, "model": k, "n_players": len(sub), "train": round(float(v["train_folds"].mean()), 4), "r2_within_pos": round(float(v["r2_within_pos_folds"].mean()), 4),
                                   "gap": round(float((v["train_folds"] - v["r2_within_pos_folds"]).mean()), 4), **d[k]} for k, v in res.items()]))
    return pd.concat(tabs, ignore_index=True)


def exp_learning_curve(n_folds: int = 10) -> pd.DataFrame:
    """학습 인원을 줄였을 때의 학습 점수와 검증 점수 (Lec4 p40–44)."""
    rows = []
    for t in TARGETS:
        sub, curves, score = load_inputs(t)
        for f in FRACS:
            for p in _map(_cv_fold, [(sub, curves, score, t, i, f) for i in range(n_folds)]):
                rows += [{"target": t, "model": k, "frac": f, **v} for k, v in p.items()]
    d = pd.DataFrame(rows).rename(columns={"r2_within_pos": "validation"})
    return d.groupby(["target", "model", "frac"], sort=False).agg(n_train=("n_train", "mean"), train=("train", "mean"), validation=("validation", "mean"), validation_std=("validation", "std")).round(4).reset_index()


# =====================================================================
# [단계: 그림] 보고서용 (영문 라벨)
# =====================================================================
def plot_learning_curve(tab: pd.DataFrame, save: bool = True, y_min: float = -0.6):
    """위: 경기 최고속도, 아래: 종합 성과 점수. 두 선이 벌어질수록 과적합이다."""
    plt = reg._plt()
    shown = [m for m in MODELS if m != "곡선 50점 + Ridge"]
    fig, axes = plt.subplots(2, len(shown), figsize=(14, 5.6), sharey=True)
    for row, t, label in zip(axes, TARGETS, ("in-game top speed", "composite score")):
        for ax, m in zip(row, shown):
            d = tab[(tab["model"] == m) & (tab["target"] == t)].sort_values("n_train")
            for col, color, name in (("train", reg._ORANGE, "training score"), ("validation", reg._BLUE, "validation score")):
                ax.plot(d["n_train"], d[col].clip(lower=y_min), color=color, lw=2, marker="o", ms=5, label=name)
            ax.axhline(0, color=reg._MUTED, lw=0.8)
            ax.set_ylim(y_min - 0.03, 1.02)
            reg._clean(ax, "y")
        row[0].set_ylabel(f"R² within position\n{label}", fontsize=8, color=reg._MUTED)
    for ax, m in zip(axes[0], shown):
        ax.set_title(MODELS[m], fontsize=8.5, color=reg._INK, loc="left")
    fig.supxlabel(f"number of training players (scores below {y_min} are drawn at {y_min})", fontsize=8, color=reg._MUTED)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    if save:
        fig.savefig(config.fig_path(17, "learning_curve"), dpi=config.FIG_DPI)
    return fig


# =====================================================================
# [단계: 저장] Stage 17 전체 실행
# =====================================================================
TABLE_NAMES = ("models", "learning_curve")


def run_cnn(save: bool = True) -> dict[str, pd.DataFrame]:
    """Stage 17 전체 실행과 표·그림 저장. Test는 쓰지 않는다."""
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch가 없습니다. `pip install torch==2.6.0`으로 설치하세요 (저장된 표를 읽기만 할 때는 필요 없습니다).")
    config.ensure_dirs()
    out = {"models": exp_models(), "learning_curve": exp_learning_curve()}
    for t, d in out["models"].groupby("target", sort=False):
        print(f"[확인된 결과] {TARGETS[t]}: " + ", ".join(f"{r.model} {r.r2_within_pos:.3f}" for r in d.itertuples()))
    if save:
        for n in TABLE_NAMES:
            out[n].to_csv(config.TABLES_DIR / f"17_{n}.csv", index=False)
        plot_learning_curve(out["learning_curve"], save=True)
        print(f"[확인된 결과] Stage 17 표 {len(TABLE_NAMES)}종 · 그림 1종 저장 -> reports/")
    return out


def load_or_run(force: bool = False) -> dict[str, pd.DataFrame]:
    """저장된 17_*.csv가 모두 있으면 읽고, 없거나 force=True면 전체를 다시 실행한다 (노트북용). 읽기만 할 때는 PyTorch가 없어도 된다."""
    paths = {n: config.TABLES_DIR / f"17_{n}.csv" for n in TABLE_NAMES}
    if force or not all(p.exists() for p in paths.values()):
        return run_cnn(save=True)
    print("[안내] 저장된 Stage 17 표를 읽었습니다. 다시 계산하려면 load_or_run(force=True)")
    return {n: pd.read_csv(p) for n, p in paths.items()}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_cnn(save=True)
