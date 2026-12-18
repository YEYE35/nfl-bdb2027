"""[컴바인 → 성과] Stage 16 — 좋은 선수 골라내기와 거품(Bust) 찾기 (5단계).

규칙은 돌리기 전에 reports/eda.md 6.11(D58~D63)에 적었다.

1. 선발: 모델 점수로 같은 포지션 · 같은 드래프트 연도 안에서 상위 1/3을 뽑고, 그중 실제로 종합 점수 상위 1/3이었던 비율을 잰다.
   주 평가는 두 해로 학습해 나머지 해에서 뽑는 것이다. 주 질문은 "나이 + 컴바인"이 "나이만"보다 잘 뽑는가다.
2. 거품: 드래프트 순번과 포지션으로 기대되는 종합 점수를 먼저 구하고, 실제와의 차이가 큰 선수를 찾는다.
   순번은 **이 사후 진단에서만** 쓴다. 그다음 드래프트 전 정보로 미리 맞힐 수 있는지 본다.

"거품"은 실력이 없다는 뜻이 아니라 순번에 비해 기용과 효율이 낮았다는 뜻이다. 부상과 팀 사정은 이 데이터로 구분할 수 없다.
Train 선수만 쓴다. Test는 `final_test.open_test`로만 연다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from src import config
from src.features import z_candidates as zc
from src.features.game_targets import load_game_meta
from src.features.preprocessing import create_or_load_test_split
from src.modeling import classification as clf
from src.modeling import model_compare as mc
from src.modeling import z_composite as zp
from src.modeling import z_link as zl
from src.modeling.regression import _BLUE, _GRID, _INK, _MUTED, _ORANGE, _bh_q, _clean, _plt

MAIN_MODEL = "Ridge"             # Stage 15의 D56 결과
GROUPS = {"position": "포지션", "archetype": "아키타입", "weight2": "포지션 안 체중 묶음"}
TEST_GROUPS = {"position": "주 평가", "archetype": "보조 비교"}      # Test에서 보는 묶음 (D63·D78)
AGE, COMBINE, BOTH = zp.INPUTS
PICK_REFERENCE = "실제 드래프트 순번 (사후 참고)"
UDFA_PICK = 263                  # 미지명 선수의 자리: 마지막 지명(257순위 안팎) 바로 뒤
CUT = 1.0                        # 잔차가 몇 표준편차부터 거품 / 숨은 보석인가 (D61)
N_BOOT = 2000


# =====================================================================
# [단계: 예측] 폴드마다 점수 만들기
# =====================================================================
def load_inputs() -> dict[str, object]:
    inputs = zl.load_inputs()
    return inputs | {"score": zp.CompositeScore(inputs)}


def _classifier(kind: str):
    est, grid = {"로지스틱": (LogisticRegression(class_weight="balanced", max_iter=5000), {"C": [0.001, 0.01, 0.1, 1.0]}),
                 "RBF-SVC": (SVC(class_weight="balanced"), {"C": [0.1, 0.3, 1, 3], "gamma": [0.003, 0.01, 0.03, 0.1]})}[kind]
    return GridSearchCV(est, grid, cv=StratifiedKFold(5, shuffle=True, random_state=config.SEED), scoring="average_precision")


def _fit_classifier(kind: str, X: np.ndarray, y: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    m, s = X.mean(axis=0), X.std(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _classifier(kind).fit((X - m) / s, y).decision_function((X_new - m) / s)


def _scores(inputs: dict, makers: dict, tr: np.ndarray, va: np.ndarray, full: bool = True) -> dict[tuple, np.ndarray]:
    """(모델, 묶음, 입력) → 새 선수의 점수. full=False면 Test에서 쓰는 것(주 모델 · 포지션과 아키타입)만 만든다."""
    y, out = inputs["score"](tr), {}
    for name, maker in makers.items():
        for g_name in GROUPS if full else TEST_GROUPS:
            g, X = maker(va, g_name)
            my, my_new = zl._group_center(y["composite"][tr][:, None], g[tr], g[va])
            mx, mx_new = zl._group_center(X[tr], g[tr], g[va])
            A, B = X[tr] - mx, X[va] - mx_new
            out[MAIN_MODEL, g_name, name] = mc.fit_predict(A, y["composite"][tr] - my[:, 0], B, [MAIN_MODEL])[MAIN_MODEL] + my_new[:, 0]
            if full and g_name == "position":
                for kind in ("로지스틱", "RBF-SVC"):
                    out[kind, g_name, name] = _fit_classifier(kind, A, y["top_third"][tr].astype(int), B)
    return out


def _one_split(inputs, makers, tr, va):
    return va, _scores(inputs, makers, tr, va), {k: v[va] for k, v in inputs["score"](tr).items()}


def predict_all(inputs: dict, kind: str) -> list[dict]:
    """반복마다 한 묶음: 모든 선수의 폴드 밖 점수와 실제 값. 남은 연도는 반복이 하나다."""
    everyone, makers = np.arange(len(inputs["train"])), {n: zl.FoldMaker(inputs["train"], c) for n, c in zp.INPUTS.items()}
    parts = Parallel(n_jobs=-1)(delayed(_one_split)(inputs, makers, a, b) for a, b in zp._splits(inputs, everyone, kind))
    size = 3 if kind == "year" else config.CV_N_SPLITS
    out = []
    for r in range(0, len(parts), size):
        rep = {"scores": {k: np.zeros(len(everyone)) for k in parts[0][1]}, "actual": {k: np.full(len(everyone), np.nan) for k in parts[0][2]}}
        for va, s, a in parts[r: r + size]:
            for k, v in s.items():
                rep["scores"][k][va] = v
            for k, v in a.items():
                rep["actual"][k][va] = v
        rep["scores"][PICK_REFERENCE, "-", "-"] = -inputs["train"]["draft_overall_pick"].fillna(UDFA_PICK).to_numpy(float)
        out.append(rep)
    return out


# =====================================================================
# [단계: 선발과 채점] 포지션 · 연도 안 상위 1/3
# =====================================================================
def pick_top_third(score: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """칸(포지션 · 연도)마다 점수가 높은 1/3을 뽑는다 (반올림, 최소 1명)."""
    picked = np.zeros(len(score), bool)
    for c in np.unique(cells):
        i = np.flatnonzero(cells == c)
        picked[i[np.argsort(-score[i], kind="stable")[: max(1, round(len(i) / 3))]]] = True
    return picked


def _rank_in_cell(score: np.ndarray, cells: np.ndarray) -> np.ndarray:
    return pd.Series(score).groupby(cells).rank(pct=True).to_numpy()


def _chance_p(picked: np.ndarray, label: np.ndarray, cells: np.ndarray, n_perm: int = 5000) -> float:
    """라벨을 칸 안에서 섞었을 때 이만큼 맞힐 확률. 뽑은 인원이 정해져 있으므로 초기하분포에서 바로 뽑는다."""
    rng, hits = np.random.default_rng(config.SEED), np.zeros(n_perm)
    for c in np.unique(cells):
        m = cells == c
        good, k = int(label[m].sum()), int(picked[m].sum())
        hits += rng.hypergeometric(good, int(m.sum()) - good, k, size=n_perm)
    return float((1 + (hits >= label[picked].sum()).sum()) / (1 + n_perm))


def _boot_weights(cells: np.ndarray, n_boot: int = N_BOOT) -> np.ndarray:
    """칸 안에서 선수를 다시 뽑은 횟수 (선수 × 반복)."""
    rng, W = np.random.default_rng(config.SEED), np.zeros((len(cells), n_boot))
    for c in np.unique(cells):
        i = np.flatnonzero(cells == c)
        W[i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=n_boot).T
    return W


def _precision(picked: np.ndarray, label: np.ndarray, W: np.ndarray) -> np.ndarray:
    return (W[picked] * label[picked][:, None]).sum(axis=0) / W[picked].sum(axis=0)


def evaluate_selection(reps: list[dict], cells: np.ndarray, kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(설정별 적중률 · AP) 표와, 주 질문의 짝지은 비교 표. p값과 구간은 남은 연도에서만 구한다 (D59)."""
    rows, pairs, W = [], [], _boot_weights(cells) if kind == "year" else None
    for key in reps[0]["scores"]:
        m, hit = [], []
        for r in reps:
            label, picked = r["actual"]["top_third"], pick_top_third(r["scores"][key], cells)
            hit.append(picked)
            m.append((label[picked].mean(), average_precision_score(label, _rank_in_cell(r["scores"][key], cells)), label.mean(), r["actual"]["composite"][picked].mean()))
        precision, ap, base, mean_score = np.mean(m, axis=0)
        row = {"check": kind, "model": key[0], "grouping": key[1], "inputs": key[2], "n": len(cells), "n_picked": int(hit[0].sum()), "base_rate": base, "precision": precision, "lift": precision / base, "ap": ap, "picked_mean_score": mean_score}
        if kind == "year":
            b = _precision(hit[0], reps[0]["actual"]["top_third"], W)
            row |= {"low": np.percentile(b, 2.5), "high": np.percentile(b, 97.5), "p_chance": _chance_p(hit[0], reps[0]["actual"]["top_third"], cells)}
        rows.append(row)
    if kind == "year":
        label, pick = reps[0]["actual"]["top_third"], lambda k: pick_top_third(reps[0]["scores"][k], cells)

        def add(question, a, b):
            pa, pb = pick(a), pick(b)
            d = _precision(pa, label, W) - _precision(pb, label, W)
            lo, hi = np.percentile(d, [2.5, 97.5])
            pairs.append({"question": question, "a": " · ".join(a), "b": " · ".join(b), "precision_a": label[pa].mean(), "precision_b": label[pb].mean(), "delta": label[pa].mean() - label[pb].mean(),
                          "low": lo, "high": hi, "same_players": (pa & pb).sum() / pa.sum(), "verdict": "우위" if lo > 0 else "열위" if hi < 0 else "차이 없음"})

        for g in GROUPS:
            add("컴바인을 더하면 나아지는가 (주 질문)", (MAIN_MODEL, g, BOTH), (MAIN_MODEL, g, AGE))
        for g in ("position", "weight2"):
            add("아키타입으로 묶으면 나아지는가", (MAIN_MODEL, "archetype", BOTH), (MAIN_MODEL, g, BOTH))
        for k in ("로지스틱", "RBF-SVC"):
            add("분류 모델이 나은가", (k, "position", BOTH), (MAIN_MODEL, "position", BOTH))
        add("실제 드래프트와의 거리 (사후 참고)", (MAIN_MODEL, "position", BOTH), (PICK_REFERENCE, "-", "-"))
    return pd.DataFrame(rows).round(4), pd.DataFrame(pairs).round(4)


def by_cell(inputs: dict, reps: list[dict]) -> pd.DataFrame:
    """포지션별 · 연도별 적중률 (남은 연도, 주 모델 · 포지션). 인원이 적어 참고용이다."""
    score, rows = inputs["score"], []
    cells, label = cell_names(inputs), reps[0]["actual"]["top_third"]
    for by, values in (("포지션", score.pos), ("연도", score.year)):
        for v in pd.unique(values):
            m = values == v
            row = {"by": by, "value": v, "n": int(m.sum()), "base_rate": label[m].mean()}
            for name in zp.INPUTS:
                picked = pick_top_third(reps[0]["scores"][MAIN_MODEL, "position", name], cells) & m
                row |= {"n_picked": int(picked.sum()), name: label[picked].mean()}
            row["드래프트 순번"] = label[pick_top_third(reps[0]["scores"][PICK_REFERENCE, "-", "-"], cells) & m].mean()
            rows.append(row)
    return pd.DataFrame(rows).round(3)


def cell_names(inputs: dict) -> np.ndarray:
    s = inputs["score"]
    return np.array([f"{p}{y}" for p, y in zip(s.pos, s.year)])


# =====================================================================
# [단계: 거품] 순번 + 포지션 → 기대 종합 점수, 잔차
# =====================================================================
def pick_matrix(df: pd.DataFrame) -> np.ndarray:
    """순번은 로그로 넣는다(1순위와 10순위의 차이가 200순위와 210순위의 차이보다 크다). 포지션마다 기울기를 따로 두고 미지명 표시를 더한다."""
    pick = np.log(df["draft_overall_pick"].fillna(UDFA_PICK).to_numpy(float))
    pos = np.column_stack([(df["combine_position"] == p).to_numpy(float) for p in config.POSITION_GROUPS])
    return np.column_stack([pos, pos * pick[:, None], df["draft_overall_pick"].isna().to_numpy(float)])


def _centered_x(maker: zl.FoldMaker, tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g, X = maker(va, "position")
    mx, mx_new = zl._group_center(X[tr], g[tr], g[va])
    return X[tr] - mx, X[va] - mx_new


def _expect(X: np.ndarray, y: np.ndarray, X_new: np.ndarray) -> np.ndarray:
    return np.clip(zl._ridge_predict(X, y[:, None], X_new)[:, 0], 0, 1)      # 종합 점수는 0~1 백분위다


def _expected_fold(inputs, makers, P, tr, va):
    y = inputs["score"](tr)["composite"]
    out = {"순번 + 포지션": _expect(P[tr], y[tr], P[va])}
    for name, maker in makers.items():
        A, B = _centered_x(maker, tr, va)
        out[f"순번 + {name}"] = _expect(np.hstack([P[tr], A]), y[tr], np.hstack([P[va], B]))
    return va, y[va], float(y[tr].mean()), out


def expected_models(inputs: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """순번을 이미 알 때 나이와 컴바인이 더하는 몫, 그리고 선수별 잔차(실제 - 기대)와 기대 점수 (폴드 밖 5회 평균)."""
    train, P = inputs["train"], pick_matrix(inputs["train"])
    makers, rows = {n: zl.FoldMaker(train, c) for n, c in zp.INPUTS.items()}, []
    resid, expected = np.zeros(len(train)), np.zeros(len(train))
    for kind in ("cv", "year"):
        parts = Parallel(n_jobs=-1)(delayed(_expected_fold)(inputs, makers, P, a, b) for a, b in zp._splits(inputs, np.arange(len(train)), kind))
        sst = sum(((y - m) ** 2).sum() for _, y, m, _ in parts)
        base = "순번 + 포지션"
        for name in parts[0][3]:
            err = [(y - p[name]) ** 2 for _, y, _, p in parts]
            gap = [(y - p[base]) ** 2 - e for (_, y, _, p), e in zip(parts, err)]
            if kind == "year":
                d = np.concatenate(gap) / (sst / len(train))
                se = d.std(ddof=1) / np.sqrt(len(d))
            else:
                d = np.array([g.mean() for g in gap]) / (sst / (len(train) * config.CV_N_REPEATS))
                se = zl.corrected_se(d)
            rows.append({"check": kind, "inputs": name, "r2": 1 - sum(e.sum() for e in err) / sst, "delta": d.mean(), "two_se": 2 * se,
                         "verdict": "기준" if name == base else "우위" if d.mean() > 2 * se else "열위" if d.mean() < -2 * se else "차이 없음"})
        if kind == "cv":
            for va, y, _, p in parts:
                resid[va] += (y - p[base]) / config.CV_N_REPEATS
                expected[va] += p[base] / config.CV_N_REPEATS
    return pd.DataFrame(rows).round(4), resid, expected


def residual_table(inputs: dict, resid: np.ndarray, expected: np.ndarray) -> pd.DataFrame:
    """선수별 종합 점수, 기대 점수, 표준화한 잔차와 분류 (D61). 잔차는 폴드마다 학습 선수로 매긴 점수로 구해 두 열의 차이와 조금 다르다."""
    df, z = inputs["train"], resid / resid.std()
    early = (df["draft_tier"] == "1-3R").to_numpy()
    out = df[["nfl_id", "display_name", "combine_position", "sub_position", "draft_year", "draft_overall_pick", "draft_tier", "rookie_snaps_reg", "rookie_games_reg"]].copy()
    actual = inputs["score"](np.arange(len(df)))["composite"]
    out["composite"], out["expected"], out["residual_z"] = actual.round(3), expected.round(3), z.round(3)
    out["label"] = np.where(early & (z <= -CUT), "거품", np.where(~early & (z >= CUT), "숨은 보석", "-"))
    return out


def games_check(resid: pd.DataFrame) -> pd.DataFrame:
    """거품이 '경기에 못 나온 것'인지 '나왔는데 덜 쓰인 것'인지. 부상 기록이 없어 출전 경기 수로만 짐작한다."""
    d = resid[resid["draft_tier"] == "1-3R"].assign(per_game=lambda q: q["rookie_snaps_reg"] / q["rookie_games_reg"].where(q["rookie_games_reg"] > 0))
    g = d.groupby(np.where(d["label"] == "거품", "거품", "나머지 1~3라운드"))
    return pd.DataFrame({"n": g.size(), "median_games": g["rookie_games_reg"].median(), "share_under_8_games": g["rookie_games_reg"].apply(lambda v: (v.fillna(0) < 8).mean()).round(3),
                         "median_snaps_per_game": g["per_game"].median().round(1)}).rename_axis("group").reset_index()


def residual_profile(inputs: dict, resid: np.ndarray) -> pd.DataFrame:
    """잔차와 드래프트 전 정보의 포지션 안 순위상관. 순번의 몫은 잔차에서 이미 빠졌다. q값은 표 전체에 대한 보정값이다."""
    df, rows = inputs["train"], []
    for group, m in (("1~3라운드", (df["draft_tier"] == "1-3R").to_numpy()), ("4라운드 이후·미지명", (df["draft_tier"] != "1-3R").to_numpy())):
        for c in clf.PROFILE_COLS:
            d = pd.DataFrame({"x": df[c].astype(float), "r": resid, "g": df["combine_position"]})[m].dropna()
            a, b = (d[v].rank() - d[v].rank().groupby(d["g"]).transform("mean") for v in ("x", "r"))
            rho, dof = float(np.corrcoef(a, b)[0, 1]), len(d) - d["g"].nunique() - 1
            rows.append({"group": group, "feature": c, "n": len(d), "rho": rho, "p_value": float(2 * stats.t.sf(abs(rho) * np.sqrt(dof / (1 - rho**2)), dof))})
    out = pd.DataFrame(rows)
    out["q_value"] = _bh_q(out["p_value"])
    return out.round(4)


# =====================================================================
# [단계: 거품 예측] 드래프트 전 정보로 미리 맞힐 수 있는가
# =====================================================================
def _bust_fold(inputs: dict, makers: dict, P: np.ndarray, task: str, tr: np.ndarray, va: np.ndarray, seed: int) -> dict[str, object]:
    """라벨도 폴드 안에서 만든다: 기대 점수 모델과 잔차의 표준편차를 학습 폴드에서만 구한다."""
    df, y = inputs["train"], inputs["score"](tr)["composite"]
    r_tr, pos = np.zeros(len(tr)), df["combine_position"].to_numpy()
    for a, b in StratifiedKFold(5, shuffle=True, random_state=config.SEED).split(tr, pos[tr]):
        r_tr[b] = y[tr[b]] - _expect(P[tr[a]], y[tr[a]], P[tr[b]])
    r_va, sign = y[va] - _expect(P[tr], y[tr], P[va]), -1 if task == "거품" else 1
    early = (df["draft_tier"] == "1-3R").to_numpy()
    in_tr, in_va = (early[i] == (task == "거품") for i in (tr, va))
    t, t_va = (sign * r_tr / r_tr.std() >= CUT)[in_tr].astype(int), (sign * r_va / r_tr.std() >= CUT)[in_va].astype(int)
    if not t.any() or t.all():
        return {"fold": {}, "t_va": t_va, "scores": {}}
    blocks = {"드래프트 순번 (참고)": (P[tr], P[va])} | {n: _centered_x(m, tr, va) for n, m in makers.items()}
    raw_scores: dict[str, np.ndarray] = {}
    for name, (A, B) in blocks.items():
        use = A[in_tr].std(axis=0) > 1e-9     # 이 선수들 안에서 값이 모두 같은 열은 뺀다
        for kind in ("로지스틱", "RBF-SVC"):
            raw_scores[f"{name} | {kind}"] = _fit_classifier(kind, A[in_tr][:, use], t, B[in_va][:, use])
    fold_metrics: dict[str, tuple[float, float, float]] = {}
    if t_va.any() and not t_va.all():         # 양성이 0명인 폴드는 폴드 단위 AP를 계산할 수 없으므로 OOF 집계에만 포함한다
        rng = np.random.default_rng(seed)     # 양성이 몇 명뿐이면 아무렇게나 줄 세워도 AP가 비율보다 높게 나온다. 그 평균을 기준으로 쓴다
        fold_metrics["무작위 순서"] = (float(np.mean([average_precision_score(t_va, rng.random(len(t_va))) for _ in range(500)])), 0.5, float(t_va.mean()))
        for label_name, s in raw_scores.items():
            fold_metrics[label_name] = (average_precision_score(t_va, s), roc_auc_score(t_va, s), float(t_va.mean()))
    return {"fold": fold_metrics, "t_va": t_va, "scores": raw_scores}


def predict_bust(inputs: dict) -> pd.DataFrame:
    """아무렇게나 줄 세운 것보다 나은가 (D62). 불균형은 클래스 가중치로 다룬다.

    양성 0명 폴드 드롭으로 인한 생존 편향을 투명하게 점검하기 위해, 반복별 전체 OOF AP(`ap_oof`)와 드롭 폴드 수(`n_dropped`)를 함께 보고한다.
    """
    train, P = inputs["train"], pick_matrix(inputs["train"])
    makers, tabs = {n: zl.FoldMaker(train, c) for n, c in zp.INPUTS.items()}, []
    folds = clf.make_folds(train)
    for task in ("거품", "숨은 보석"):
        raw = Parallel(n_jobs=-1)(delayed(_bust_fold)(inputs, makers, P, task, a, b, config.SEED + i) for i, (a, b) in enumerate(folds))
        parts = [r["fold"] for r in raw if r["fold"]]
        if not parts:
            continue
        n_dropped = len(raw) - len(parts)
        # 반복별 전체 OOF AP 집계 (양성 0명 폴드를 버리지 않고 모든 선수 포함)
        oof_ap: dict[str, list[float]] = {name: [] for name in parts[0]}
        for rep_idx in range(config.CV_N_REPEATS):
            chunk = raw[rep_idx * config.CV_N_SPLITS: (rep_idx + 1) * config.CV_N_SPLITS]
            if not all(c["scores"] for c in chunk):
                continue
            t_rep = np.concatenate([c["t_va"] for c in chunk])
            if not t_rep.any() or t_rep.all():
                continue
            rng = np.random.default_rng(config.SEED + rep_idx)
            oof_ap["무작위 순서"].append(float(np.mean([average_precision_score(t_rep, rng.random(len(t_rep))) for _ in range(500)])))
            for name in parts[0]:
                if name == "무작위 순서":
                    continue
                s_rep = np.concatenate([c["scores"][name] for c in chunk])
                oof_ap[name].append(float(average_precision_score(t_rep, s_rep)))

        ref = np.array([p["무작위 순서"][0] for p in parts])
        for name in parts[0]:
            ap, auc, base = np.array([p[name] for p in parts]).T
            d = ap - ref
            se = zl.corrected_se(d) if (name != "무작위 순서" and len(d) >= 2) else 0.0
            p_val = float(2 * stats.t.sf(abs(d.mean()) / se, len(d) - 1)) if (se > 0 and len(d) >= 2) else np.nan
            verdict = "기준" if name == "무작위 순서" else "표본 부족" if se == 0 else "우위" if d.mean() > 2 * se else "열위" if d.mean() < -2 * se else "차이 없음"
            tabs.append({"task": task, "model": name, "n_folds": len(parts), "n_dropped": n_dropped, "base_rate": base.mean(), "ap": ap.mean(),
                         "ap_oof": float(np.mean(oof_ap[name])) if oof_ap[name] else np.nan, "roc_auc": auc.mean(), "delta": d.mean(), "two_se": 2 * se,
                         "p_value": p_val, "verdict": verdict})
    out = pd.DataFrame(tabs)
    out["q_value"] = _bh_q(out["p_value"])
    return out.round(4)


# =====================================================================
# [단계: 검증] 누수 검사와 Test 평가
# =====================================================================
def check_held_out_year_unused(inputs: dict) -> bool:
    """남은 해 선수의 성과를 뒤섞어도 그 해 선수에게 준 점수가 그대로인지 확인한다."""
    import copy

    score, year = inputs["score"], inputs["score"].year
    tr, va = np.flatnonzero(year != 2025), np.flatnonzero(year == 2025)
    other, rng = copy.deepcopy(score), np.random.default_rng(config.SEED)
    other.usage[va], other.kpi[va] = other.usage[rng.permutation(va)] * 3 + 7, other.kpi[rng.permutation(va)] * 3 + 7
    make = lambda: {BOTH: zl.FoldMaker(inputs["train"], zp.INPUTS[BOTH])}
    a, b = (_scores(inputs | {"score": s}, make(), tr, va, full=False) for s in (score, other))
    return all(np.allclose(a[k], b[k]) for k in a)


def holdout_result(inputs: dict, fit: np.ndarray, held: np.ndarray) -> pd.DataFrame:
    """fit 선수로 학습해 held 선수 중에서 한 번 뽑는다. 주 평가는 포지션 묶음, 보조 비교는 아키타입이다 (D63·D78).

    `minus_age`는 같은 묶음의 "나이만"과의 차이, `minus_position`은 같은 입력의 포지션 묶음과의 차이다.
    """
    makers = {n: zl.FoldMaker(inputs["train"], c) for n, c in zp.INPUTS.items()}
    s = _scores(inputs, makers, fit, held, full=False)
    s[PICK_REFERENCE, "-", "-"] = -inputs["train"]["draft_overall_pick"].fillna(UDFA_PICK).to_numpy(float)[held]
    cells, actual = cell_names(inputs)[held], {k: v[held] for k, v in inputs["score"](fit).items()}
    label, W = actual["top_third"], _boot_weights(cells)
    picked, rows = {k: pick_top_third(v, cells) for k, v in s.items()}, []
    for (model, g, name), v in s.items():
        mine = picked[model, g, name]
        b = _precision(mine, label, W)
        row = {"role": TEST_GROUPS.get(g, "사후 참고"), "model": model, "grouping": g, "inputs": name, "n_test": len(held), "n_picked": int(mine.sum()), "base_rate": label.mean(), "precision": label[mine].mean(), "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5),
               "ap": average_precision_score(label, _rank_in_cell(v, cells)), "p_chance": _chance_p(mine, label, cells)}
        for col, other in (("minus_age", (MAIN_MODEL, g if g in TEST_GROUPS else "position", AGE)), ("minus_position", (MAIN_MODEL, "position", name))):
            if other in picked and other != (model, g, name):
                d = b - _precision(picked[other], label, W)
                row |= {col: label[mine].mean() - label[picked[other]].mean(), f"{col}_low": np.percentile(d, 2.5), f"{col}_high": np.percentile(d, 97.5)}
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def _load_with_test() -> tuple[dict, np.ndarray, np.ndarray]:
    """Train과 Test를 이어 붙인 입력. 보정 계수와 기준은 모두 Train으로만 정한다."""
    games, _ = load_game_meta()
    master = pd.read_parquet(config.PROCESSED_FILES["master_player_table"])
    train, test = create_or_load_test_split(master)
    z, _, _ = zc.build_z_candidates(zc.load_rookie_plays(games, master.set_index("nfl_id")), master, include_test=True)
    both, summary = pd.concat([train, test], ignore_index=True), pd.read_csv(config.TABLES_DIR / "9_z_candidates.csv")
    inputs = {"train": both, "z": z.reindex(both["nfl_id"]).reset_index(drop=True), "passed": summary[summary["status"].str.startswith("통과")].reset_index(drop=True)}
    return inputs | {"score": zp.CompositeScore(inputs)}, np.arange(len(train)), np.arange(len(train), len(both))


def evaluate_on_test() -> pd.DataFrame:
    """봉인된 Test 102명의 최종 평가. `final_test.open_test`만 부른다."""
    from src.modeling import final_test

    final_test.require_open()
    return holdout_result(*_load_with_test())


# =====================================================================
# [단계: 그림] 보고서용 (영문 라벨)
# =====================================================================
_INPUT_EN = {AGE: "age only", COMBINE: "combine only", BOTH: "age + combine"}


def plot_selection(tab: pd.DataFrame, save: bool = True):
    """남은 연도에서 뽑은 선수의 적중률. 점선은 아무나 뽑았을 때다."""
    plt = _plt()
    d, g_en = tab[tab["check"] == "year"], {"position": "position", "archetype": "type within position", "weight2": "weight split"}
    rows = [(f"{MAIN_MODEL}, {_INPUT_EN[i]} (by {g_en[g]})", (MAIN_MODEL, g, i), _BLUE) for i in zp.INPUTS for g in GROUPS]
    rows += [(f"{en}, {_INPUT_EN[i]}", (k, "position", i), _ORANGE) for k, en in (("로지스틱", "Logistic"), ("RBF-SVC", "RBF-SVC")) for i in zp.INPUTS]
    rows += [("Actual draft order (hindsight)", (PICK_REFERENCE, "-", "-"), _INK)]
    v = d.set_index(["model", "grouping", "inputs"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for y, (_, key, col) in enumerate(rows):
        r = v.loc[key]
        ax.errorbar(r["precision"], y, xerr=[[r["precision"] - r["low"]], [r["high"] - r["precision"]]], fmt="o", ms=6, color=col, elinewidth=1.2)
    ax.axvline(d["base_rate"].iloc[0], color=_MUTED, lw=1, ls="--")
    ax.text(d["base_rate"].iloc[0], -0.9, "pick at random", fontsize=8, color=_MUTED, ha="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=_INK)
    ax.invert_yaxis()
    ax.set_xlabel("share of picked players who were truly top third (held-out years, 95% bootstrap interval)", fontsize=8, color=_MUTED)
    _clean(ax)
    fig.tight_layout()
    if save:
        fig.savefig(config.fig_path(16, "selection"), dpi=config.FIG_DPI)
    return fig


def plot_residuals(resid: pd.DataFrame, save: bool = True, n_names: int = 1):
    """드래프트 순번(가로) × 종합 성과 점수(세로). 이름은 포지션마다 차이가 가장 큰 선수다."""
    plt = _plt()
    fig, axes = plt.subplots(1, 5, figsize=(15, 4.4), sharey=True)
    d = resid.assign(pick=resid["draft_overall_pick"].fillna(UDFA_PICK + 12))
    for ax, pos in zip(axes, config.POSITION_GROUPS):
        g = d[d["combine_position"] == pos]
        for lab, col, name in (("-", "#c4ccd4", "close to expected"), ("거품", _ORANGE, "Bust: rounds 1-3, far below expected"), ("숨은 보석", _BLUE, "Steal: round 4 or later, far above expected")):
            q = g[g["label"] == lab]
            ax.scatter(q["pick"], q["composite"], s=22, color=col, label=name, zorder=2 if lab != "-" else 1)
        for lab, q in (("거품", g.nsmallest(n_names, "residual_z")), ("숨은 보석", g.nlargest(n_names, "residual_z"))):
            for _, r in q[q["label"] == lab].iterrows():
                left = r["pick"] < 130
                ax.annotate(r["display_name"], (r["pick"], r["composite"]), xytext=(6 if left else -6, 0), textcoords="offset points", fontsize=7.5, color=_INK, ha="left" if left else "right", va="center",
                            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85), zorder=4)
        line = g[g["draft_overall_pick"].notna()].sort_values("pick")
        ax.plot(line["pick"], line["expected"].rolling(7, center=True, min_periods=1).mean(), color=_INK, lw=1.2, label="expected from pick and position")
        ax.axvline(UDFA_PICK, color=_GRID, lw=1)
        ax.text(UDFA_PICK + 12, -0.09, "undrafted", fontsize=7, color=_MUTED, ha="center")
        ax.set_title(pos, fontsize=10, color=_INK, loc="left")
        ax.set_xticks([1, 100, 200])
        ax.set_ylim(-0.12, 1.06)
        _clean(ax, "y")
    axes[0].set_ylabel("composite performance score", fontsize=8, color=_MUTED)
    fig.supxlabel("overall draft pick", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    if save:
        fig.savefig(config.fig_path(16, "bust_steal"), dpi=config.FIG_DPI)
    return fig


def plot_bust_prediction(tab: pd.DataFrame, save: bool = True):
    plt = _plt()
    names = {AGE: "Age only", COMBINE: "Combine only", BOTH: "Age + combine", "드래프트 순번 (참고)": "Draft pick (reference)"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.1), sharey=True)
    for ax, task, title in zip(axes, ("거품", "숨은 보석"), ("Bust among rounds 1-3", "Steal among round 4 or later")):
        d = tab[tab["task"] == task].set_index("model")
        for y, n in enumerate(names):
            for k, (kind, col, lab) in enumerate((("로지스틱", _BLUE, "Logistic"), ("RBF-SVC", _ORANGE, "SVC, RBF kernel"))):
                r = d.loc[f"{n} | {kind}"]
                ax.errorbar(r["ap"], y + (k - 0.5) * 0.25, xerr=r["two_se"], fmt="o", ms=6, color=col, elinewidth=1.2, label=lab if y == 0 else None)
        ax.axvline(d.loc["무작위 순서", "ap"], color=_INK, lw=1, ls="--")
        ax.set_title(f"{title} (random order: {d.loc['무작위 순서', 'ap']:.2f})", fontsize=9, color=_INK, loc="left")
        ax.set_yticks(range(len(names)), list(names.values()), color=_INK)
        _clean(ax)
    axes[0].invert_yaxis()
    fig.supxlabel("average precision (bars: 2 corrected SE of the difference from random order)", fontsize=8, color=_MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    if save:
        fig.savefig(config.fig_path(16, "bust_prediction"), dpi=config.FIG_DPI)
    return fig


TABLES = ("selection", "selection_pairs", "by_cell", "expected_models", "residuals", "games_check", "profile", "bust_prediction")


def run_selection(save: bool = True) -> dict[str, object]:
    """선발 평가와 거품 분석을 실행한다. Test는 쓰지 않는다."""
    config.ensure_dirs()
    out = dict(load_inputs())
    cells = cell_names(out)
    year, cv = predict_all(out, "year"), predict_all(out, "cv")
    a, out["selection_pairs"] = evaluate_selection(year, cells, "year")
    out["selection"] = pd.concat([a, evaluate_selection(cv, cells, "cv")[0]], ignore_index=True)
    out["by_cell"] = by_cell(out, year)
    out["expected_models"], resid, expected = expected_models(out)
    out["residuals"] = residual_table(out, resid, expected)
    out["games_check"], out["profile"] = games_check(out["residuals"]), residual_profile(out, resid)
    out["bust_prediction"] = predict_bust(out)
    print(f"[확인된 결과] {out['residuals']['label'].value_counts().to_dict()}")
    if save:
        for name in TABLES:
            out[name].to_csv(config.TABLES_DIR / f"16_{name}.csv", index=False)
        plot_selection(out["selection"])
        plot_residuals(out["residuals"])
        plot_bust_prediction(out["bust_prediction"])
    return out


def load_or_run(force: bool = False) -> dict[str, object]:
    """저장된 표가 모두 있으면 불러오고, 없거나 force=True면 다시 계산한다."""
    paths = {name: config.TABLES_DIR / f"16_{name}.csv" for name in TABLES}
    if force or not all(p.exists() for p in paths.values()):
        return run_selection(save=True)
    return load_inputs() | {name: pd.read_csv(p) for name, p in paths.items()}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    run_selection()
