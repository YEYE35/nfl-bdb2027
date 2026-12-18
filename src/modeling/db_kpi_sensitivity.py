"""[경기 단독 · 컴바인+경기 통합] DB 전용 효율 KPI 신뢰도 검증 및 상수 0.5 대치 분산 왜곡 분리 민감도 (Train 전용).

D80 동결 원칙을 엄격히 준수하여 Test 102명은 일절 열람하지 않으며, Train 408명 내부에서만 두 가지 사후 보강 검증을 수행한다.

1. DB 전용 수비 효율 KPI 후보 검증 (컴바인 X 미열람, 사전 반분 신뢰도 r_SB >= 0.5 & n >= 30 게이트)
   - `player_play.csv`: cushion, 단독 태클률, 합산 태클률(단독+어시스트), 로스 태클(TFL)률 (원본 + REML ContextBLUP)
   - `game_play_peaks.parquet`: DB 본인 hip_flip_max(|o - dir| 각도 전환 속도, 원본 + REML ContextBLUP)
   - 참고: `pass_defensed`/`interception` 개인 컬럼과 22인 상대 WR 좌표(`Allowed Separation`)는 원본 데이터에 부재.

2. 상수 0.5 대치 분산 왜곡 분리 보고 (5×5 반복 층화 CV & 연도별 LOGO, Ridge, 공식 포지션 기준)
   - Track A: DB(97명, 기용 단독 트랙) vs 비-DB(DL·OL·WR·TE 311명) 분리 평가
   - Track B: 효율 KPI 보유 195명(0.5 대치 0명) 단독 서브셋에서 종합(Z) · 기용(U) · 효율(E) 분리 평가
   - Track C: 저노출 116명·DB의 0.5 상수 대치(Z_0.5) vs 가용 축(기용 U) 직접 사용(Z_avail) 민감도 및 노출 플래그 점검

산출: reports/tables/101_db_kpi_reliability.csv, 101_05_separation_tracks.csv, 101_z_avail_sensitivity.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from src import config
from src.features import game_targets as gt
from src.features import z_candidates as zc
from src.modeling import z_composite as zp
from src.modeling import z_link as zl

DB_CONTEXT = (
    "lined_up_position",
    "coverage_assignment",
    "team_coverage_man_zone",
    "team_coverage_type",
    "down",
    "yards_to_go_bin",
    "offense_formation",
)
MIN_RELIABILITY = 0.5
MIN_PLAYERS = 30
N_REP_REL = 50


# =====================================================================
# [데이터: 경기 단독] [단계: 피처·타겟 검증] DB 전용 효율 KPI 후보 추출 & 신뢰도
# =====================================================================
def load_db_rookie_plays(
    games: pd.DataFrame,
    players: pd.DataFrame,
    train_db_ids: np.ndarray,
) -> pd.DataFrame:
    """Train DB 선수의 루키 정규·포스트시즌 플레이 기록과 `hip_flip_max`를 결합한다."""
    cols = [
        "game_id", "play_id", "nfl_id",
        "lined_up_position", "coverage_assignment", "team_coverage_man_zone",
        "team_coverage_type", "down", "yards_to_go", "offense_formation",
        "cushion", "tackle", "assist", "tackle_for_loss",
    ]
    pp = pd.read_csv(config.RAW_FILES["player_play"], usecols=cols)
    pp = pp[pp["nfl_id"].isin(train_db_ids)].copy()
    pp = pp.merge(games[["game_id", "season", "season_type"]], on="game_id", how="left")
    pp = pp.merge(players[["nfl_id", "draft_year"]], on="nfl_id", how="left")
    pp = pp[(pp["season"] == pp["draft_year"]) & (pp["season_type"].isin(config.TARGET_SEASON_TYPES))].copy()

    pp["yards_to_go_bin"] = pd.cut(
        pp["yards_to_go"], [-1, 3, 7, 12, 200], labels=["short", "med", "long", "xlong"]
    ).astype("object").fillna("NA")

    # DB 후보 지표 (NaN 태클은 해당 플레이 미기록 = 0.0 처리)
    pp["v_db_cushion"] = pd.to_numeric(pp["cushion"], errors="coerce")
    tkl = (pd.to_numeric(pp["tackle"], errors="coerce") == 1.0).astype(float)
    ast = (pd.to_numeric(pp["assist"], errors="coerce") == 1.0).astype(float)
    tfl = pp["tackle_for_loss"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).fillna(0.0).astype(float)
    pp["v_db_tackle_rate"] = tkl
    pp["v_db_comb_tackle_rate"] = ((tkl > 0) | (ast > 0)).astype(float)
    pp["v_db_tfl_rate"] = tfl

    peaks = pd.read_parquet(
        config.PROCESSED_FILES["game_play_peaks"],
        columns=["game_id", "play_id", "nfl_id", "hip_flip_max"],
    )
    peaks = peaks[peaks["nfl_id"].isin(train_db_ids)]
    pp = pp.merge(peaks, on=["game_id", "play_id", "nfl_id"], how="left")
    pp["v_db_hip_flip"] = pd.to_numeric(pp["hip_flip_max"], errors="coerce")
    return pp.reset_index(drop=True)


def _split_half_db(
    df: pd.DataFrame,
    val_col: str,
    model: zc.ContextBLUP | None,
    n_rep: int = N_REP_REL,
    seed: int = config.SEED,
) -> tuple[float, float, float, int, float]:
    """Train DB 선수의 경기를 무작위로 반씩 나눠 Spearman-Brown 반분 신뢰도와 95% 구간을 산출한다."""
    d = df.loc[df[val_col].notna(), ["nfl_id", "game_id", val_col, *DB_CONTEXT]].copy()
    counts = d.groupby("nfl_id").size()
    keep_ids = counts[counts >= config.MIN_KPI_PLAYS].index
    d = d[d["nfl_id"].isin(keep_ids)].copy()
    n_players = int(d["nfl_id"].nunique())
    if n_players < 10:
        return np.nan, np.nan, np.nan, n_players, 0.0

    # 각 선수의 경기가 최소 2경기 이상이어야 반분 가능
    games_per_player = d.groupby("nfl_id")["game_id"].nunique()
    valid_ids = games_per_player[games_per_player >= 2].index
    d = d[d["nfl_id"].isin(valid_ids)].copy()
    n_players = int(d["nfl_id"].nunique())
    median_plays = float(d.groupby("nfl_id").size().median())

    if model is not None:
        d["_resid"] = model.residual(d, d[val_col])

    pg = d[["nfl_id", "game_id"]].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rs: list[float] = []
    for _ in range(n_rep):
        g = pg.assign(u=rng.random(len(pg)))
        g["half"] = g.groupby("nfl_id")["u"].rank(method="first").astype(int) % 2
        m = d.merge(g[["nfl_id", "game_id", "half"]], on=["nfl_id", "game_id"])
        if model is None:
            half = m.groupby(["nfl_id", "half"])[val_col].mean().unstack().dropna()
        else:
            shrunk = model.shrink(m["_resid"], [m["nfl_id"], m["half"]])
            half = shrunk["blup"].unstack().dropna()
        if len(half) < 10:
            continue
        r = float(half.iloc[:, 0].corr(half.iloc[:, 1]))
        rs.append(2 * r / (1 + r) if r > 0 else r)

    if not rs:
        return np.nan, np.nan, np.nan, n_players, median_plays
    arr = np.array(rs, dtype=float)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), n_players, median_plays


def eval_db_kpi_candidates(inputs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DB 효율 KPI 후보 5종(원본 + REML ContextBLUP = 10종)의 반분 신뢰도와 실력 타당성을 검증한다."""
    train = inputs["train"]
    db_train = train[train["combine_position"] == "DB"].copy()
    db_ids = db_train["nfl_id"].to_numpy()
    games, players = gt.load_game_meta()
    plays = load_db_rookie_plays(games, players, db_ids)

    candidates = [
        ("db_cushion", "스냅 시 리시버 간격(Cushion)", -1),
        ("db_tackle_rate", "스냅당 단독 태클률", +1),
        ("db_comb_tackle_rate", "스냅당 합산 태클률(단독+어시스트)", +1),
        ("db_tfl_rate", "스냅당 로스 태클(TFL)률", +1),
        ("db_hip_flip", "경기 트래킹 자세전환 속도(Hip Flip)", +1),
    ]

    usage_ref = inputs["z"].loc[db_train.index, ["rookie_snaps_reg", "career_start_rate"]].copy()
    usage_ref["nfl_id"] = db_ids
    usage_ref["draft_pick"] = db_train["draft_overall_pick"].fillna(263.0).to_numpy()
    usage_ref = usage_ref.set_index("nfl_id")

    rows: list[dict[str, object]] = []
    player_vals = pd.DataFrame(index=db_ids)

    for col, label, direction in candidates:
        vcol = f"v_{col}"
        valid_rows = plays[plays[vcol].notna()]
        fill_rate = float(len(valid_rows) / len(plays)) if len(plays) else 0.0

        # 1) 원본 평균
        r_sb, lo, hi, n_pl, med_p = _split_half_db(plays, vcol, model=None)
        raw_series = valid_rows.groupby("nfl_id")[vcol].agg(["mean", "size"])
        raw_s = raw_series.loc[raw_series["size"] >= config.MIN_KPI_PLAYS, "mean"].reindex(db_ids)
        player_vals[col] = raw_s
        r_start = float((raw_s * direction).corr(usage_ref["career_start_rate"], method="spearman"))
        r_snaps = float((raw_s * direction).corr(usage_ref["rookie_snaps_reg"], method="spearman"))
        r_pick = float((raw_s * direction).corr(-usage_ref["draft_pick"], method="spearman"))
        passed = bool(np.isfinite(r_sb) and r_sb >= MIN_RELIABILITY and n_pl >= MIN_PLAYERS)
        rows.append({
            "column": col, "label": label, "variant": "원본 평균", "fill_rate": round(fill_rate, 4),
            "n_players_20plus": n_pl, "median_plays": round(med_p, 1),
            "r_sb": round(r_sb, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "context_r2": np.nan, "rho_career_start": round(r_start, 4),
            "rho_rookie_snaps": round(r_snaps, 4), "rho_draft_pick": round(r_pick, 4),
            "gate_pass": passed,
        })

        # 2) REML ContextBLUP 보정본
        model = zc.ContextBLUP(DB_CONTEXT).fit(valid_rows, valid_rows[vcol])
        r_sb_b, lo_b, hi_b, n_pl_b, med_p_b = _split_half_db(plays, vcol, model=model)
        shrunk = model.shrink(model.residual(valid_rows, valid_rows[vcol]), [valid_rows["nfl_id"]])
        blup_s = shrunk.loc[shrunk["n"] >= config.MIN_KPI_PLAYS, "blup"].reindex(db_ids)
        player_vals[f"{col}_blup"] = blup_s
        r_start_b = float((blup_s * direction).corr(usage_ref["career_start_rate"], method="spearman"))
        r_snaps_b = float((blup_s * direction).corr(usage_ref["rookie_snaps_reg"], method="spearman"))
        r_pick_b = float((blup_s * direction).corr(-usage_ref["draft_pick"], method="spearman"))
        passed_b = bool(np.isfinite(r_sb_b) and r_sb_b >= MIN_RELIABILITY and n_pl_b >= MIN_PLAYERS)
        rows.append({
            "column": f"{col}_blup", "label": f"{label} (상황 보정 BLUP)", "variant": "REML BLUP",
            "fill_rate": round(fill_rate, 4), "n_players_20plus": n_pl_b, "median_plays": round(med_p_b, 1),
            "r_sb": round(r_sb_b, 4), "ci_low": round(lo_b, 4), "ci_high": round(hi_b, 4),
            "context_r2": round(float(model.context_r2_), 4), "rho_career_start": round(r_start_b, 4),
            "rho_rookie_snaps": round(r_snaps_b, 4), "rho_draft_pick": round(r_pick_b, 4),
            "gate_pass": passed_b,
        })

    tab = pd.DataFrame(rows)
    print(f"[확인된 결과] DB 효율 KPI 후보 10종 검증 완료 | r_SB >= 0.5 & n >= 30 통과: {int(tab['gate_pass'].sum())}종")
    return tab, player_vals


# =====================================================================
# [데이터: 컴바인+경기 통합] [단계: 검증] 상수 0.5 대치 분산 왜곡 분리 & 가용 축 민감도
# =====================================================================
class FlexibleCompositeScore(zp.CompositeScore):
    """기존 0.5 상수 대치(`mode='fill_05'`)와 가용 축 직접 사용(`mode='available_only'`)을 비교하는 타겟 생성기."""

    def __init__(self, inputs: dict, mode: str = "fill_05", extra_db_kpi: pd.Series | None = None, db_direction: int = 1):
        super().__init__(inputs)
        self.mode = mode
        if extra_db_kpi is not None:
            train = inputs["train"]
            db_col = extra_db_kpi.reindex(train["nfl_id"]).to_numpy(float) * db_direction
            self.kpi = np.column_stack([self.kpi, db_col])
            self.has_kpi = np.isfinite(self.kpi).any(axis=1)

    def __call__(self, fit: np.ndarray) -> dict[str, np.ndarray]:
        n = len(self.pos)
        is_fit = np.zeros(n, dtype=bool)
        is_fit[fit] = True
        usage = np.full(self.usage.shape, np.nan)
        kpi = np.full(self.kpi.shape, np.nan)
        for p in np.unique(self.pos):
            in_pos = self.pos == p
            pos_fit = in_pos & is_fit
            fallback_ref = pos_fit if pos_fit.any() else is_fit
            for y in np.unique(self.year):
                cell = in_pos & (self.year == y)
                cell_fit = cell & is_fit
                if cell_fit.sum() >= zp.MIN_COHORT:
                    ref = cell_fit
                elif cell_fit.sum() == 0:
                    ref = cell
                else:
                    ref = fallback_ref
                for k in range(usage.shape[1]):
                    usage[cell, k] = zp._percentile(self.usage[cell, k], self.usage[ref, k])
            for k in range(kpi.shape[1]):
                kpi[in_pos, k] = zp._percentile(self.kpi[in_pos, k], self.kpi[fallback_ref, k])
        a = usage.mean(axis=1)
        with np.errstate(invalid="ignore"):
            count = np.isfinite(kpi).sum(axis=1)
            b = np.where(count > 0, np.nansum(kpi, axis=1) / np.maximum(count, 1), np.nan)

        if self.mode == "fill_05":
            both = (a + np.where(np.isfinite(b), b, 0.5)) / 2.0
        elif self.mode == "available_only":
            # 효율 기록이 없으면 0.5로 수축하지 않고 가용 축(기용 점수 a)을 그대로 사용
            both = np.where(np.isfinite(b), (a + b) / 2.0, a)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        total, top = np.full(n, np.nan), np.full(n, np.nan)
        for p in np.unique(self.pos):
            in_pos = self.pos == p
            pos_fit = in_pos & is_fit
            ref = pos_fit if pos_fit.any() else is_fit
            total[in_pos] = zp._percentile(both[in_pos], both[ref])
            top[in_pos] = both[in_pos] >= np.quantile(both[ref], 1 - config.STARTER_TOP_FRACTION)
        return {"composite": total, "top_third": top, "usage": a, "efficiency": b}


def _eval_subset(
    train: pd.DataFrame,
    score: zp.CompositeScore,
    subset_idx: np.ndarray,
    target: str,
    x_cols: list[str],
    kind: str,
    add_has_kpi_flag: bool = False,
) -> dict[str, object]:
    """지정된 선수 서브셋에서 공식 포지션 중심화 + Ridge의 5×5 CV / LOGO 성능을 계산한다."""
    pos = score.pos
    year = score.year
    everyone = np.arange(len(train))

    if kind == "year":
        splits = [(subset_idx[year[subset_idx] != y], subset_idx[year[subset_idx] == y]) for y in np.unique(year)]
    else:
        cv = RepeatedStratifiedKFold(n_splits=config.CV_N_SPLITS, n_repeats=config.CV_N_REPEATS, random_state=config.SEED)
        splits = [(subset_idx[i], subset_idx[j]) for i, j in cv.split(subset_idx, pos[subset_idx])]

    maker = zl.FoldMaker(train, x_cols, fill="regression")
    sse = sse_g = sst = 0.0
    folds, held_errors = [], []
    for tr, va in splits:
        pool = np.setdiff1d(everyone, va)
        y = score(pool)[target]
        g, X = maker(va, "position")
        if add_has_kpi_flag:
            X = np.column_stack([X, score.has_kpi.astype(float)])
        my, my_new = zl._group_center(y[tr][:, None], g[tr], g[va])
        mx, mx_new = zl._group_center(X[tr], g[tr], g[va])
        pred = my_new[:, 0] + zl._ridge_predict(X[tr] - mx, y[tr][:, None] - my, X[va] - mx_new)[:, 0]
        e = (y[va] - pred) ** 2
        eg = (y[va] - my_new[:, 0]) ** 2
        et = (y[va] - y[tr].mean()) ** 2
        sse += float(e.sum())
        sse_g += float(eg.sum())
        sst += float(et.sum())
        folds.append(float(e.mean()))
        held_errors.append(e)

    n_scored = len(subset_idx) * (1 if kind == "year" else config.CV_N_REPEATS)
    scale = sst / n_scored
    return {
        "n": int(len(subset_idx)),
        "r2_total": round(float(1 - sse / sst), 4),
        "r2_within": round(float(1 - sse / sse_g), 4),
        "fold_error": np.array(folds) / scale,
        "player_error": np.concatenate(held_errors) / scale,
    }


def eval_05_separation_and_sensitivity(
    inputs: dict,
    db_kpi_series: pd.Series | None = None,
    db_kpi_dir: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """상수 0.5 대치 분산 왜곡 분리(Track A/B) 및 가용 축·DB KPI 보강 민감도(Track C)를 실행한다."""
    train = inputs["train"]
    everyone = np.arange(len(train))
    score_05 = FlexibleCompositeScore(inputs, mode="fill_05")
    score_avail = FlexibleCompositeScore(inputs, mode="available_only")

    is_db = (score_05.pos == "DB")
    idx_db = np.flatnonzero(is_db)
    idx_non_db = np.flatnonzero(~is_db)
    idx_has_eff = np.flatnonzero(score_05.has_kpi)

    # Track A & B: 서브셋 · 축 분리 평가
    track_specs = [
        ("전체 408명 (기존 Z_0.5)", score_05, everyone, "composite", False),
        ("Track A: DB 97명 (기용 단독)", score_05, idx_db, "usage", False),
        ("Track A: 비-DB 311명 (종합 Z_0.5)", score_05, idx_non_db, "composite", False),
        ("Track B: 효율보유 195명 (종합 Z)", score_05, idx_has_eff, "composite", False),
        ("Track B: 효율보유 195명 (기용 U 단독)", score_05, idx_has_eff, "usage", False),
        ("Track B: 효율보유 195명 (효율 E 단독)", score_05, idx_has_eff, "efficiency", False),
    ]
    rows_ab: list[dict[str, object]] = []
    for label, sc, idx, target, flag in track_specs:
        for kind in ("cv", "year"):
            res = {name: _eval_subset(train, sc, idx, target, cols, kind, flag) for name, cols in zp.INPUTS.items()}
            d_comb, se_comb, v_comb = zp._verdict(res["나이 + 컴바인"], res["나이만"], kind, "나이만", "나이 + 컴바인")
            rows_ab.append({
                "track": label, "check": kind, "n": res["나이만"]["n"], "target": target,
                "r2_age": res["나이만"]["r2_total"], "r2_combine": res["컴바인만"]["r2_total"],
                "r2_both": res["나이 + 컴바인"]["r2_total"],
                "r2_within_combine": res["컴바인만"]["r2_within"],
                "r2_within_both": res["나이 + 컴바인"]["r2_within"],
                "delta_combine_over_age": round(float(d_comb), 4),
                "two_se": round(float(2 * se_comb), 4),
                "verdict": v_comb,
            })

    # Track C: Z_0.5 vs Z_avail vs Z_avail + 노출 플래그 (+ 통과 DB KPI 보강 시 추가)
    s05_full = score_05(everyone)
    sav_full = score_avail(everyone)
    rho_avail = float(pd.Series(s05_full["composite"]).corr(pd.Series(sav_full["composite"]), method="spearman"))
    top_agree_avail = float((s05_full["top_third"] == sav_full["top_third"]).mean())

    sens_specs = [
        ("기존 Z_0.5 (결측·DB=0.5)", score_05, False, 1.0, 1.0),
        ("대안 Z_avail (가용 축=기용 U 직접 사용)", score_avail, False, rho_avail, top_agree_avail),
        ("대안 Z_avail + 사후 노출플래그(has_kpi, 누수 반증용·입력금지)", score_avail, True, rho_avail, top_agree_avail),
    ]
    if db_kpi_series is not None:
        score_db = FlexibleCompositeScore(inputs, mode="fill_05", extra_db_kpi=db_kpi_series, db_direction=db_kpi_dir)
        sdb_full = score_db(everyone)
        rho_db = float(pd.Series(s05_full["composite"]).corr(pd.Series(sdb_full["composite"]), method="spearman"))
        top_agree_db = float((s05_full["top_third"] == sdb_full["top_third"]).mean())
        sens_specs.append(("보강 Z_with_DB_KPI (신뢰도 통과 DB 지표 반영)", score_db, False, rho_db, top_agree_db))

    rows_c: list[dict[str, object]] = []
    for label, sc, flag, rho_ref, agree_ref in sens_specs:
        for kind in ("cv", "year"):
            res = {name: _eval_subset(train, sc, everyone, "composite", cols, kind, flag) for name, cols in zp.INPUTS.items()}
            d_comb, se_comb, v_comb = zp._verdict(res["나이 + 컴바인"], res["나이만"], kind, "나이만", "나이 + 컴바인")
            rows_c.append({
                "variant": label, "check": kind, "n": len(everyone),
                "rho_vs_z05": round(rho_ref, 4), "top_third_agree_vs_z05": round(agree_ref, 4),
                "r2_age": res["나이만"]["r2_total"], "r2_combine": res["컴바인만"]["r2_total"],
                "r2_both": res["나이 + 컴바인"]["r2_total"],
                "delta_combine_over_age": round(float(d_comb), 4),
                "two_se": round(float(2 * se_comb), 4),
                "verdict": v_comb,
            })

    tab_ab = pd.DataFrame(rows_ab)
    tab_c = pd.DataFrame(rows_c)
    print(
        f"[확인된 결과] 0.5 분리·민감도 완료 | Z_0.5 vs Z_avail 순위상관={rho_avail:.4f}, "
        f"상위 1/3 일치율={top_agree_avail:.4f}"
    )
    return tab_ab, tab_c


def run_db_kpi_and_sensitivity(save: bool = True) -> dict[str, pd.DataFrame]:
    """DB 효율 KPI 신뢰도 검증 + 0.5 상수 대치 분리 민감도 전체 실행 (Train 408명 전용)."""
    config.ensure_dirs()
    inputs = zl.load_inputs()
    db_tab, db_vals = eval_db_kpi_candidates(inputs)

    # 사전 게이트(r_SB >= 0.5 & n >= 30) 통과 + REML BLUP 우선으로 최고 신뢰도 후보 1종 선택(민감도 참고용)
    passed_blup = db_tab[(db_tab["gate_pass"]) & (db_tab["variant"] == "REML BLUP")].sort_values("r_sb", ascending=False)
    best_db_series = None
    best_db_dir = 1
    if len(passed_blup) > 0:
        best_col = str(passed_blup.iloc[0]["column"])
        best_db_series = db_vals[best_col]
        best_db_dir = -1 if "cushion" in best_col else 1
        print(f"[확인된 결과] DB 민감도 참고 지표 선정(신뢰도 1위 BLUP): {best_col} (r_SB={passed_blup.iloc[0]['r_sb']:.4f})")

    tab_ab, tab_c = eval_05_separation_and_sensitivity(inputs, best_db_series, best_db_dir)
    if save:
        db_tab.to_csv(config.TABLES_DIR / "101_db_kpi_reliability.csv", index=False)
        tab_ab.to_csv(config.TABLES_DIR / "101_05_separation_tracks.csv", index=False)
        tab_c.to_csv(config.TABLES_DIR / "101_z_avail_sensitivity.csv", index=False)
        print("[확인된 결과] 표 3종 저장 -> reports/tables/101_*.csv")
    return {"db_kpi": db_tab, "tracks": tab_ab, "sensitivity": tab_c}


if __name__ == "__main__":
    run_db_kpi_and_sensitivity(save=True)
