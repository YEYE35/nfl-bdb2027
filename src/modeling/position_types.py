"""[컴바인 → 역할 · 성과] 포지션 안의 유형이 세부 포지션과 종합 점수로 이어지는가 (Stage 18).

Stage 5에서 공식 포지션 안을 둘로 나눈 유형을 그대로 쓴다. 규칙은 돌리기 전에 reports/eda.md 6.12(D66~D70)에 적었다.

- 대응 : 유형 × 세부 포지션(등록 포지션, 실제로 가장 많이 선 자리)
- 관계 : 두 유형의 종합 성과 점수 차이
- 예측 : 유형을 더하면 종합 점수를 더 잘 맞히는가 (유형은 폴드마다 다시 만든다)

모든 비교에 같은 인원 비율로 체중만으로 나눈 묶음을 기준선으로 둔다. 세부 포지션은 해석용이고 예측 입력이 아니다.
Test 선수는 쓰지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.features.archetypes import POSITIONS, within_position_types
from src.modeling import z_composite as zp
from src.modeling import z_link as zl
from src.modeling.regression import _BLUE, _INK, _MUTED, _ORANGE, _bh_q, _clean, _plt

STABLE_ARI = 0.75
N_PERM, N_BOOT = 5000, 2000
SPLITS = {"type": "유형", "weight2": "체중만으로 나눔"}
SCORES = {"composite": "종합 점수", "usage": "기용 점수 (해석용)", "efficiency": "효율 점수 (해석용)"}
TABLES = ("summary", "crosstab", "association", "score", "prediction", "prediction_pairs")


# =====================================================================
# [단계: 묶음 만들기] 유형과 체중 기준선
# =====================================================================
def load_inputs() -> dict[str, object]:
    inputs = zl.load_inputs()
    train = inputs["train"]
    everyone = np.arange(len(train))
    score = zp.CompositeScore(inputs)
    label, weight2, model = within_position_types(train, everyone, n_boot=50)
    reg = pd.read_csv(config.RAW_FILES["players"]).set_index("nfl_id")["nfl_position"].reindex(train["nfl_id"]).to_numpy()
    pp = pd.read_csv(config.RAW_FILES["player_play"], usecols=["nfl_id", "lined_up_position"]).dropna()
    pp = pp[pp["nfl_id"].isin(train["nfl_id"])]
    line = pp.groupby("nfl_id")["lined_up_position"].agg(lambda s: s.value_counts().sort_index().idxmax()).reindex(train["nfl_id"]).to_numpy()
    return inputs | {"score_maker": score, "scores": score(everyone), "type": label, "weight2": weight2, "model": model, "roles": {"등록 포지션": reg, "가장 많이 선 자리": line}}


# =====================================================================
# [단계: 대응] 유형 × 세부 포지션
# =====================================================================
def _chi2(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    o = pd.crosstab(a, b).to_numpy(float)
    e = o.sum(1, keepdims=True) * o.sum(0) / o.sum()
    c = ((o - e) ** 2 / e).sum()
    return c, np.sqrt(c / o.sum() / max(1, min(o.shape) - 1))


def role_tables(inputs: dict, n_perm: int = N_PERM) -> tuple[pd.DataFrame, pd.DataFrame]:
    pos, rng = inputs["train"]["combine_position"].to_numpy(), np.random.default_rng(config.SEED)
    cross, rows = [], []
    for source, role in inputs["roles"].items():
        for p in POSITIONS:
            m = (pos == p) & pd.notna(role)
            r = role[m].astype(str)
            t = pd.crosstab(inputs["type"][m], r)
            for a in t.index:
                cross += [{"source": source, "position": p, "type": a, "role": c, "n": t.loc[a, c], "share": t.loc[a, c] / t.loc[a].sum()} for c in t.columns]
            row = {"source": source, "position": p, "n": m.sum(), "n_roles_5plus": (pd.Series(r).value_counts() >= 5).sum()}
            for s in SPLITS:
                c, v = _chi2(inputs[s][m], r)
                null = np.array([_chi2(rng.permutation(inputs[s][m]), r)[0] for _ in range(n_perm if s == "type" else 0)])
                row[f"v_{s}"] = v
                if s == "type":
                    row["p_type"] = (1 + (null >= c - 1e-9).sum()) / (1 + n_perm)
            rows.append(row)
    return pd.DataFrame(cross).round(3), pd.DataFrame(rows).round(4)


# =====================================================================
# [단계: 관계] 두 유형의 점수 차이 (D68)
# =====================================================================
def score_table(inputs: dict, n_perm: int = N_PERM, n_boot: int = N_BOOT) -> pd.DataFrame:
    """차이 = 무거운 쪽 - 가벼운 쪽. p값은 같은 포지션 · 같은 연도 안에서 점수를 섞어 구한다."""
    train, rng = inputs["train"], np.random.default_rng(config.SEED)
    pos, year, w = train["combine_position"].to_numpy(), train["draft_year"].to_numpy(), train["combine_weight"]
    top = inputs["scores"]["top_third"]
    rows = []
    for target in SCORES:
        for split in SPLITS:
            for p in POSITIONS:
                y0 = inputs["scores"][target]
                m = (pos == p) & np.isfinite(y0)
                if m.sum() < 20:
                    continue
                y, g, yr = y0[m], inputs[split][m], year[m]
                heavy = w[m].groupby(g).mean().idxmax()
                h = g == heavy
                a, b = y[h], y[~h]
                d = a.mean() - b.mean()
                Y = zl.permute_within(y, yr, n_perm, seed=config.SEED)
                null = Y[h].mean(axis=0) - Y[~h].mean(axis=0)
                null = null[1:] if null.shape[0] == n_perm + 1 else null
                boot = rng.choice(a, (n_boot, len(a))).mean(1) - rng.choice(b, (n_boot, len(b))).mean(1)
                rows.append({"target": target, "split": split, "position": p, "heavier": heavy, "n_heavy": h.sum(), "n_light": (~h).sum(), "mean_heavy": a.mean(), "mean_light": b.mean(),
                             "delta": d, "low": np.quantile(boot, 0.025), "high": np.quantile(boot, 0.975), "r": np.corrcoef(h, y)[0, 1],
                             "top_heavy": top[m][h].mean(), "top_light": top[m][~h].mean(), "p_value": (1 + (np.abs(null) >= abs(d) - 1e-12).sum()) / (1 + len(null))})
    t = pd.DataFrame(rows)
    t["q_value"] = t.groupby(["target", "split"])["p_value"].transform(_bh_q)
    return t.round(4)


# =====================================================================
# [단계: 예측] 유형을 더하면 점수를 더 잘 맞히는가 (D69)
# =====================================================================
MODELS = ("포지션 평균", "포지션 × 유형 평균", "포지션 × 체중 묶음 평균", "나이 + 컴바인", "나이 + 컴바인 + 유형", "나이 + 컴바인 + 체중 묶음")
PAIRS = ((1, 0, "유형만 더함"), (2, 0, "체중 묶음만 더함"), (1, 2, "유형 vs 체중 묶음"), (4, 3, "나이 + 컴바인에 유형을 더함"), (5, 3, "나이 + 컴바인에 체중 묶음을 더함"), (4, 5, "나이 + 컴바인에서 유형 vs 체중 묶음"))


def _indicators(g: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """포지션마다 0/1 열 하나 (그 포지션의 두 묶음 중 이름이 뒤인 쪽이 1)."""
    last = {p: max(set(g[pos == p])) for p in POSITIONS}
    return np.column_stack([((pos == p) & (g == last[p])).astype(float) for p in POSITIONS])


def predict_table(inputs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, score = inputs["train"], inputs["score_maker"]
    everyone, pos = np.arange(len(train)), score.pos
    maker = zl.FoldMaker(train, zp.INPUTS["나이 + 컴바인"])
    rows, pairs = [], []
    for kind in ("cv", "year"):
        errors, sst = [], 0.0
        for i, j in zp._splits(inputs, everyone, kind):
            label, weight2, _ = within_position_types(train, i)
            y = score(i)["composite"]
            _, X = maker(j, "position")
            pred = [zl._group_center(y[i][:, None], g[i], g[j])[1][:, 0] for g in (pos, label, weight2)]
            my, my_new = zl._group_center(y[i][:, None], pos[i], pos[j])
            for extra in (None, label, weight2):
                F = X if extra is None else np.column_stack([X, _indicators(extra, pos)])
                mx, mx_new = zl._group_center(F[i], pos[i], pos[j])
                pred.append(my_new[:, 0] + zl._ridge_predict(F[i] - mx, y[i][:, None] - my, F[j] - mx_new)[:, 0])
            errors.append(np.column_stack([(y[j] - p) ** 2 for p in pred]))
            sst += ((y[j] - y[i].mean()) ** 2).sum()
        E = np.vstack(errors)
        per = sst / len(E)
        rows += [{"check": kind, "model": m, "r2_total": 1 - E[:, k].sum() / sst} for k, m in enumerate(MODELS)]
        res = [{"fold_error": np.array([e[:, k].mean() for e in errors]) / per, "player_error": E[:, k] / per} for k in range(len(MODELS))]
        for a, b, question in PAIRS:
            d, se, _ = zp._verdict(res[a], res[b], kind, "")
            pairs.append({"check": kind, "question": question, "a": MODELS[a], "b": MODELS[b], "delta": d, "two_se": 2 * se, "verdict": "우위" if d > 2 * se else "열위" if d < -2 * se else "차이 없음"})
    return pd.DataFrame(rows).round(4), pd.DataFrame(pairs).round(4)


def check_types_ignore_held_out(inputs: dict) -> bool:
    """채점할 선수의 기록을 뒤섞어도 학습 선수의 유형이 그대로인지 확인한다."""
    train, rng = inputs["train"], np.random.default_rng(config.SEED)
    held = rng.choice(len(train), len(train) // 5, replace=False)
    pool = np.setdiff1d(np.arange(len(train)), held)
    other = train.copy()
    cols = inputs["model"].scaler_.cols_
    other.loc[other.index[held], cols] = train.iloc[rng.permutation(held)][cols].to_numpy() * 1.5
    return bool((within_position_types(train, pool)[0][pool] == within_position_types(other, pool)[0][pool]).all())


# =====================================================================
# [단계: 시각화]
# =====================================================================
def plot_roles(crosstab: pd.DataFrame, save: bool = True):
    plt = _plt()
    d = crosstab[crosstab["source"] == "등록 포지션"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.9), gridspec_kw={"wspace": 0.3})
    for ax, p in zip(axes, ("DL", "DB", "OL")):
        t = d[d["position"] == p].pivot(index="type", columns="role", values="n").fillna(0)
        s = t.div(t.sum(axis=1), axis=0)
        ax.imshow(s, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(t)):
            for j in range(t.shape[1]):
                ax.text(j, i, int(t.iloc[i, j]), ha="center", va="center", fontsize=10, color="white" if s.iloc[i, j] > 0.55 else _INK)
        ax.set_xticks(range(t.shape[1]), t.columns)
        ax.set_yticks(range(len(t)), t.index)
        ax.tick_params(length=0, labelsize=9, colors=_MUTED)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(p, loc="left", fontsize=11, color=_INK)
    fig.text(0.125, -0.06, "Number of players by combine-based type (rows) and registered NFL position (columns). Shade = share within the type.", fontsize=8.5, color=_MUTED)
    if save:
        fig.savefig(config.fig_path(18, "roles"), dpi=config.FIG_DPI, bbox_inches="tight")
    return fig


def plot_scores(score: pd.DataFrame, save: bool = True):
    plt = _plt()
    d = score[score["target"] == "composite"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for k, (split, color, name) in enumerate((("type", _BLUE, "type from combine (Stage 5)"), ("weight2", _ORANGE, "split by weight only"))):
        t = d[d["split"] == split].set_index("position").loc[POSITIONS]
        y = np.arange(len(t)) + (k - 0.5) * 0.28
        ax.hlines(y, t["low"], t["high"], color=color, lw=2)
        ax.plot(t["delta"], y, "o", color=color, ms=7, label=name)
    ax.axvline(0, color=_MUTED, lw=1)
    ax.set_yticks(range(len(POSITIONS)), POSITIONS)
    ax.invert_yaxis()
    _clean(ax)
    ax.set_xlabel("composite score: heavier group minus lighter group (0-1 scale, 95% interval)", fontsize=9, color=_MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    if save:
        fig.savefig(config.fig_path(18, "scores"), dpi=config.FIG_DPI, bbox_inches="tight")
    return fig


def run_position_types(save: bool = True) -> dict[str, object]:
    config.ensure_dirs()
    out = load_inputs()
    g = out["model"].group_profiles_[["combine_position", "archetype", "archetype_name", "n"]]
    out["summary"] = g.merge(out["model"].summary_[["combine_position", "silhouette", "stability_ari"]], on="combine_position").assign(stable=lambda d: d["stability_ari"] >= STABLE_ARI)
    out["crosstab"], out["association"] = role_tables(out)
    out["score"] = score_table(out)
    out["prediction"], out["prediction_pairs"] = predict_table(out)
    if save:
        for name in TABLES:
            out[name].to_csv(config.TABLES_DIR / f"18_{name}.csv", index=False)
        plot_roles(out["crosstab"])
        plot_scores(out["score"])
    return out


def load_or_run(force: bool = False) -> dict[str, object]:
    """저장된 표가 모두 있으면 불러오고, 없거나 force=True면 다시 계산한다."""
    paths = {name: config.TABLES_DIR / f"18_{name}.csv" for name in TABLES}
    if force or not all(p.exists() for p in paths.values()):
        return run_position_types(save=True)
    return load_inputs() | {name: pd.read_csv(p) for name, p in paths.items()}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_position_types()
