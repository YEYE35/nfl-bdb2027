"""[경기 단독] 성과 지표 Z 후보(Z-1 · Z-2 · Z-3)를 한 표로 만들고, 믿을 수 있는 값인지 잰다 (Stage 9).

좋은 선수의 기준 Z를 미리 하나로 정하지 않고 후보를 모두 만든다 (규칙은 reports/eda.md 6장).
- Z-1 : 루키 시즌 기록의 단순 평균 (움직임 4종, EPA, 역할별 KPI)
- Z-2 : 같은 기록에서 상황(다운·대형·커버리지·루트·정렬 위치)의 영향을 빼고, 기록이 적은 선수는 0 쪽으로 당긴 값(BLUP)
- Z-3 : 출전과 커리어 (루키 스냅, 주전 여부, 폭발 플래그, 연평균 선발 비율)

이 모듈은 컴바인 값(X)을 전혀 읽지 않는다. Z를 고르는 일은 다음 단계에서 정해 둔 규칙으로만 한다.

절대 준수 규칙:
- 상황 보정 계수, 분산 성분, 상위 1/3 컷은 Train 선수로만 정한다.
- 결과 표에는 기본으로 Train 선수만 넣는다. Test 선수 값은 마지막 단계에서 `include_test=True`로만 만든다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src import config
from src.features.game_targets import RelativeTargetEncoder, Y_RAW, load_game_meta

MIN_Z_PLAYERS = 30          # 이보다 적은 인원에서만 잴 수 있는 후보는 쓰지 않는다
GAMES_PER_SEASON = 17       # 정규시즌 팀당 경기 수 (2023~2025)
LAST_SEASON = 2025


# =====================================================================
# [데이터: 경기 단독] [단계: Z 후보 목록]
# =====================================================================
@dataclass(frozen=True)
class PlayMetric:
    """플레이마다 값이 하나씩 있는 성과 지표. 평균을 내면 Z-1, 상황을 보정하면 Z-2가 된다."""
    label: str
    positions: tuple[str, ...]
    better: int                  # +1 = 클수록 좋음, -1 = 작을수록 좋음
    context: tuple[str, ...]     # Z-2에서 보정할 상황


_PLAY = ("down_c", "ytg_c", "offense_formation")
_COVER = ("team_coverage_man_zone", "team_coverage_type")
_ROUTE = ("route_ran", "lined_up_position")
_BLOCK = ("lined_up_position", "rushers_c")
ALL = tuple(config.POSITION_GROUPS)
PLAY_METRICS: dict[str, PlayMetric] = {
    "avg_epa_for_team": PlayMetric("출전 중 우리 팀 기준 평균 EPA", ALL, 1, ("side_pass",) + _PLAY + _COVER),
    "wrte_avg_separation": PlayMetric("패스 순간 수비수와의 거리", ("WR", "TE"), 1, _ROUTE + _PLAY + _COVER),
    "wrte_target_rate": PlayMetric("루트당 타깃 비율", ("WR", "TE"), 1, _ROUTE + _PLAY + _COVER),
    "wrte_avg_yac_oe": PlayMetric("기대 대비 캐치 후 야드", ("WR", "TE"), 1, _ROUTE + _PLAY + _COVER),
    "dl_avg_get_off": PlayMetric("스냅 후 출발 시간", ("DL",), -1, ("lined_up_position", "is_pass") + _PLAY),
    "dl_pressure_rate": PlayMetric("패스러시 압박 성공률", ("DL",), 1, ("lined_up_position",) + _PLAY + _COVER),
    "dl_avg_time_to_pressure": PlayMetric("압박까지 걸린 시간", ("DL",), -1, ("lined_up_position",) + _PLAY),
    "ol_pressure_allowed_rate": PlayMetric("압박 허용률", ("OL",), -1, _BLOCK + _PLAY),
    "ol_avg_peak_pressure_prob": PlayMetric("최대 압박 허용 확률", ("OL",), -1, _BLOCK + _PLAY),
    "ol_avg_time_to_pressure_allowed": PlayMetric("압박을 허용할 때까지 버틴 시간", ("OL",), 1, _BLOCK + _PLAY),
}
MOVEMENT: dict[str, str] = {
    "g_smax_top5pct_mean": "경기 최고속도", "g_accel_tan_p99": "추진 가속",
    "g_decel_tan_p99": "제동 감속", "g_centripetal_p99": "횡가속",
}
CAREER: dict[str, str] = {
    "rookie_snaps_reg": "루키 정규시즌 스냅 수", "starter_flag": "주전 여부 (포지션 내 스냅 상위 1/3)",
    "is_explosive_speed_abs": "폭발 플래그 (포지션 내 최고속도 상위 20%)", "career_start_rate": "연평균 선발 비율",
}


def z_catalog() -> pd.DataFrame:
    """Z 후보 전체 목록. `use`: 공통 = 모든 선수에게 있음, 역할 = 그 포지션에만 있음, 참고 = 움직임(Y)이라 고르지 않음."""
    rows = [("Z-1", c, label, ALL, 1, "참고") for c, label in MOVEMENT.items()]
    for family, suffix in (("Z-1", ""), ("Z-2", "_blup")):
        rows += [(family, c + suffix, m.label + (" (상황 보정)" if suffix else ""), m.positions, m.better,
                  "공통" if m.positions == ALL else "역할") for c, m in PLAY_METRICS.items()]
    rows += [("Z-3", c, label, ALL, 1, "참고" if c == "is_explosive_speed_abs" else "공통") for c, label in CAREER.items()]
    return pd.DataFrame(rows, columns=["family", "column", "label", "positions", "better", "use"])


# =====================================================================
# [데이터: 경기 단독] [단계: 데이터 로딩] 루키 시즌 플레이 기록
# =====================================================================
def load_rookie_plays(games: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """루키 시즌 REG+POST 플레이를 불러와 지표(`v_*`)와 상황 컬럼을 붙인다.

    players: index가 `nfl_id`이고 `draft_year`, `combine_position`이 있는 표
    """
    cols = ["game_id", "play_id", "nfl_id", "team_abbr", "possession_team", "down", "yards_to_go", "offense_formation",
            "team_coverage_man_zone", "team_coverage_type", "lined_up_position", "route_ran", "pass_result", "target",
            "expected_points_added", "separation_at_pass_forward", "yards_after_catch", "expected_yards_after_catch",
            "pass_rushers_encountered", "pressure_allowed", "peak_pressure_probability_allowed", "time_to_pressure_allowed",
            "player_get_off", "time_to_pressure"]
    pp = pd.read_csv(config.RAW_FILES["player_play"], usecols=cols)
    pp = pp[pp["nfl_id"].isin(players.index)].merge(games[["game_id", "season", "season_type", "week"]], on="game_id")
    pp = pp[(pp["season"] == pp["nfl_id"].map(players["draft_year"])) & pp["season_type"].isin(config.TARGET_SEASON_TYPES)].reset_index(drop=True)

    pos = pp["nfl_id"].map(players["combine_position"])
    offense = pp["team_abbr"] == pp["possession_team"]
    is_pass, route, block = pp["pass_result"].notna(), pp["route_ran"].notna(), pp["pass_rushers_encountered"].notna()
    epa = pp["expected_points_added"]
    raw = {
        "avg_epa_for_team": epa.where(offense, -epa),   # 원본은 공격팀 기준이라 수비수는 부호를 뒤집는다
        "wrte_avg_separation": pp["separation_at_pass_forward"].where(route),
        "wrte_target_rate": pp["target"].astype("float64").where(route),
        "wrte_avg_yac_oe": (pp["yards_after_catch"] - pp["expected_yards_after_catch"]).where(route),
        "dl_avg_get_off": pp["player_get_off"],
        "dl_pressure_rate": pp["time_to_pressure"].notna().astype(float).where(is_pass & pp["player_get_off"].notna()),
        "dl_avg_time_to_pressure": pp["time_to_pressure"],
        "ol_pressure_allowed_rate": pp["pressure_allowed"].astype("float64").where(block),
        "ol_avg_peak_pressure_prob": pp["peak_pressure_probability_allowed"].where(block),
        "ol_avg_time_to_pressure_allowed": pp["time_to_pressure_allowed"].where(block),
    }
    for c, v in raw.items():
        pp[f"v_{c}"] = v.where(pos.isin(PLAY_METRICS[c].positions))

    # 상황: 스냅 전에 정해지거나 작전으로 주어진 것만 쓴다. 드롭백 시간과 쿠션은 선수 실력의 결과이기도 해서 뺀다
    pp["is_pass"] = np.where(is_pass, "pass", "run")
    pp["side_pass"] = np.where(offense, "off_", "def_") + pp["is_pass"]
    pp["down_c"] = pp["down"].astype(int).astype(str)
    pp["ytg_c"] = pd.cut(pp["yards_to_go"], [-np.inf, 3, 6, 10, np.inf], labels=["1-3", "4-6", "7-10", "11+"]).astype(str)
    pp["rushers_c"] = pp["pass_rushers_encountered"].clip(upper=3).astype("Int64").astype(str)
    return pp


# =====================================================================
# [데이터: 경기 단독] [단계: Z-2] 상황 보정 + 스냅 수 보정 (계층 모형)
#   y_im = (상황의 영향) + a_i + e_im,   a_i ~ N(0, s_u^2),  e_im ~ N(0, s_e^2)
#   BLUP:  a_i = [n_i·s_u^2 / (n_i·s_u^2 + s_e^2)] × (선수 i의 잔차 평균)
#   기록이 많으면 자기 평균을 거의 그대로 쓰고, 적으면 0(평균적인 선수) 쪽으로 당긴다 (partial pooling)
# =====================================================================
class ContextBLUP:
    """선수별 랜덤 절편 모형. REML로 분산 성분을 추정한다 (`statsmodels.MixedLM`과 같은 모형).

    Train 선수의 플레이로 `fit`하면 보정 계수와 분산이 고정되고, `transform`은 그 값으로 어떤 선수든 계산한다.
    """

    def __init__(self, context: tuple[str, ...]):
        self.context = list(context)

    def _design(self, d: pd.DataFrame) -> np.ndarray:
        x = pd.get_dummies(d[self.context].astype("object").where(d[self.context].notna(), "NA").astype(str), dtype=float)
        if not hasattr(self, "columns_"):   # 20번도 안 나온 상황은 따로 추정하지 않고, 범주마다 가장 흔한 값을 기준으로 둔다
            keep = [c for c in x.columns if x[c].sum() >= 20]
            base = [max((c for c in keep if c.startswith(v + "_")), key=lambda c: x[c].sum()) for v in self.context]
            self.columns_ = [c for c in keep if c not in base]
        return np.column_stack([np.ones(len(x)), x.reindex(columns=self.columns_, fill_value=0.0).to_numpy()])

    def fit(self, d: pd.DataFrame, y: pd.Series) -> "ContextBLUP":
        X, y = self._design(d), y.to_numpy(dtype=float)
        # 다른 열의 조합으로 만들어지는 열은 버린다 (예: 커버리지 종류를 알면 맨투맨/존도 정해진다)
        r = np.abs(np.diag(np.linalg.qr(X, mode="r")))
        self.keep_ = np.flatnonzero(r > 1e-8 * r.max())
        X = X[:, self.keep_]
        g, _ = pd.factorize(d["nfl_id"])
        n = np.bincount(g).astype(float)
        sx = np.column_stack([np.bincount(g, X[:, j]) for j in range(X.shape[1])])
        sy = np.bincount(g, y)
        xx, xy, yy, (N, p) = X.T @ X, X.T @ y, float(y @ y), X.shape

        def solve(log_ratio):                   # ratio = s_u^2 / s_e^2
            ratio = np.exp(log_ratio)
            w = ratio / (1 + ratio * n)
            A = xx - (sx * w[:, None]).T @ sx
            b = xy - sx.T @ (w * sy)
            beta = np.linalg.solve(A, b)
            var_e = (yy - float(w @ sy**2) - float(b @ beta)) / (N - p)
            neg_loglik = 0.5 * ((N - p) * np.log(var_e) + np.log1p(ratio * n).sum() + np.linalg.slogdet(A)[1])
            return neg_loglik, beta, var_e, ratio

        best = minimize_scalar(lambda t: solve(t)[0], bounds=(-18, 4), method="bounded", options={"xatol": 1e-6})
        _, self.beta_, self.var_e_, ratio = solve(best.x)
        self.var_u_ = ratio * self.var_e_
        self.context_r2_ = 1 - float(((y - X @ self.beta_) ** 2).mean() / y.var())
        return self

    def residual(self, d: pd.DataFrame, y: pd.Series) -> pd.Series:
        """상황의 영향을 뺀 플레이별 값."""
        return pd.Series(y.to_numpy(dtype=float) - self._design(d)[:, self.keep_] @ self.beta_, index=d.index)

    def shrink(self, resid: pd.Series, by: list[pd.Series]) -> pd.DataFrame:
        """묶음별 잔차 평균을 기록 수에 맞춰 0 쪽으로 당긴다. `by`에 (선수, 반쪽)을 주면 반쪽마다 계산한다."""
        g = resid.groupby(by).agg(["mean", "size"])
        weight = g["size"] * self.var_u_ / (g["size"] * self.var_u_ + self.var_e_)
        return pd.DataFrame({"blup": weight * g["mean"], "n": g["size"], "weight": weight})


# =====================================================================
# [데이터: 경기 단독] [단계: 타깃 생성] Z 후보 표
# =====================================================================
def career_start_rate(players: pd.DataFrame) -> pd.Series:
    """드래프트 이후 정규시즌 경기 가운데 선발로 나온 비율 (1시즌 17경기 기준). 연차가 달라도 비교할 수 있게 시즌 수로 나눈다."""
    c = pd.read_csv(config.RAW_FILES["player_career_successes"], usecols=["nfl_id", "career_games_started"])
    seasons = LAST_SEASON - players["draft_year"] + 1
    return c.set_index("nfl_id")["career_games_started"].reindex(players.index) / (GAMES_PER_SEASON * seasons)


def build_z_candidates(
    plays: pd.DataFrame,
    master: pd.DataFrame,
    include_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, ContextBLUP]]:
    """선수 × Z 후보 표, 지표별 기록 수, 적합한 BLUP 모형을 돌려준다. 기준은 모두 Train 선수로만 정한다.

    플레이 지표는 기록이 `MIN_KPI_PLAYS`개 이상인 선수만, 움직임은 `low_exposure`가 아닌 선수만 값을 갖는다.
    """
    info = master.set_index("nfl_id")
    is_train = ~info.index.isin(pd.read_csv(config.TEST_IDS_PATH)["nfl_id"])
    train_ids = info.index[is_train]
    keep = info.index if include_test else train_ids
    z, n_obs, models = pd.DataFrame(index=keep), pd.DataFrame(index=keep), {}

    labels = RelativeTargetEncoder().fit(master[is_train]).transform(master).set_index("nfl_id")
    exposed = ~info["low_exposure"].astype(bool)
    for c in MOVEMENT:
        z[c] = info[c].where(exposed)
        n_obs[c] = info["g_n_plays"]
    for c, m in PLAY_METRICS.items():
        d = plays[plays[f"v_{c}"].notna()]
        fit = d[d["nfl_id"].isin(train_ids)]
        model = models[c] = ContextBLUP(m.context).fit(fit, fit[f"v_{c}"])
        out = model.shrink(model.residual(d, d[f"v_{c}"]), [d["nfl_id"]])
        enough = out["n"] >= config.MIN_KPI_PLAYS
        z[c] = d.groupby("nfl_id")[f"v_{c}"].mean().where(enough)
        z[f"{c}_blup"] = out["blup"].where(enough)
        n_obs[c] = n_obs[f"{c}_blup"] = out["n"]
    for c in ("rookie_snaps_reg", "starter_flag", "is_explosive_speed_abs"):
        z[c] = labels[c].astype(float)
    z["career_start_rate"] = career_start_rate(info)
    n_obs["is_explosive_speed_abs"] = info["g_n_plays"]
    order = z_catalog()["column"]
    return z[order], n_obs.reindex(columns=order), models


# =====================================================================
# [데이터: 경기 단독] [단계: 검증] 반분 신뢰도 (Train)
# =====================================================================
def _half_corr(half: pd.DataFrame, group: pd.Series, rng: np.random.Generator | None = None) -> float:
    """집단 평균을 뺀 두 반쪽의 상관에 Spearman–Brown 보정을 한다. rng를 주면 선수를 복원추출한다."""
    h = half.dropna()
    if rng is not None:
        h = h.iloc[rng.integers(0, len(h), len(h))]
    g = group.reindex(h.index).to_numpy()
    h = h.reset_index(drop=True)
    h = h - h.groupby(g).transform("mean")
    r = float(h.iloc[:, 0].corr(h.iloc[:, 1]))
    return 2 * r / (1 + r) if r > 0 else r


def z_reliability(
    z: pd.DataFrame,
    plays: pd.DataFrame,
    peaks: pd.DataFrame,
    models: dict[str, ContextBLUP],
    train: pd.DataFrame,
    n_rep: int = 50,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """선수의 경기를 무작위로 반씩 나눠 같은 지표를 두 번 만들고 얼마나 일치하는지 잰다 (0 = 잡음, 1 = 완전 일치).

    - 플레이 지표와 움직임: 선수마다 자기 경기를 반씩 나눈다.
    - 스냅 수와 주전 여부: 시즌 합계라서 정규시즌 **주차**를 반씩 나눈다(모든 선수에게 같은 주차). 결장도 0스냅으로 센다.
    - 선발 비율: 경기별 선발 기록이 없어 나눌 수 없다.

    `reliability`는 포지션 평균을, `reliability_sub`는 세부 포지션 평균을 뺀 값이다(세부 포지션은 해석용).
    `se`는 선수를 복원추출했을 때의 흔들림, `null`은 플레이를 선수끼리 뒤섞었을 때의 BLUP 신뢰도다.
    BLUP은 기록 수로 당기는 정도가 두 반쪽에서 같으므로, 그것만으로 신뢰도가 생기지 않는지 `null`이 0인지로 확인한다.
    """
    info = train.set_index("nfl_id")
    pos, sub = info["combine_position"], info["sub_position"]
    rng = np.random.default_rng(seed)
    acc = {c: {k: [] for k in ("reliability", "reliability_sub", "se", "null")} for c in z.columns}

    def add(col, half):
        acc[col]["reliability"].append(_half_corr(half, pos))
        acc[col]["reliability_sub"].append(_half_corr(half, sub))
        acc[col]["se"].append(_half_corr(half, pos, rng))

    def split_games(d):
        u = d[["nfl_id", "game_id"]].drop_duplicates()
        u = u.assign(u=rng.random(len(u)))
        u["half"] = u.groupby("nfl_id")["u"].rank(method="first").astype(int) % 2
        return d.merge(u[["nfl_id", "game_id", "half"]], on=["nfl_id", "game_id"])

    jobs = {}
    for c in PLAY_METRICS:
        d = plays[plays[f"v_{c}"].notna() & plays["nfl_id"].isin(z.index[z[c].notna()])]
        if d["nfl_id"].nunique() >= MIN_Z_PLAYERS:
            jobs[c] = d[["nfl_id", "game_id"]].assign(v=d[f"v_{c}"], resid=models[c].residual(d, d[f"v_{c}"]))
    move = peaks[peaks["season_type"].isin(config.TARGET_SEASON_TYPES) & peaks["nfl_id"].isin(z.index[z["g_smax_top5pct_mean"].notna()])]
    reg = plays[(plays["season_type"] == "REG") & plays["nfl_id"].isin(info.index)]
    per_week = reg.groupby(["nfl_id", "week"]).size().unstack(fill_value=0).reindex(info.index, fill_value=0)

    def top_flag(half, fraction):   # 반쪽마다 포지션 안에서 상위 비율을 다시 정한다
        cut = half.groupby(pos.reindex(half.index)).transform(lambda s: s.quantile(1 - fraction))
        return (half >= cut).astype(float)

    for _ in range(n_rep):
        for c, d in jobs.items():
            h = split_games(d)
            by = [h["nfl_id"], h["half"]]
            add(c, h["v"].groupby(by).mean().unstack())
            add(f"{c}_blup", models[c].shrink(h["resid"], by)["blup"].unstack())
            mixed = pd.Series(rng.permutation(h["resid"].to_numpy()), index=h.index)
            acc[f"{c}_blup"]["null"].append(_half_corr(models[c].shrink(mixed, by)["blup"].unstack(), pos))
        h = split_games(move)
        for c in MOVEMENT:
            raw, fn = Y_RAW[c]
            half = h.groupby(["nfl_id", "half"])[raw].agg(fn).unstack().dropna()
            add(c, half)
            if c == "g_smax_top5pct_mean":
                add("is_explosive_speed_abs", top_flag(half, config.EXPLOSIVE_TOP_FRACTION))
        weeks = rng.permutation(per_week.columns.to_numpy())
        half = pd.concat([per_week[weeks[::2]].sum(axis=1), per_week[weeks[1::2]].sum(axis=1)], axis=1)
        add("rookie_snaps_reg", half)
        add("starter_flag", top_flag(half, config.STARTER_TOP_FRACTION))

    rows = {c: {k: (np.std(v, ddof=1) if k == "se" else np.mean(v)) if v else np.nan for k, v in a.items()} for c, a in acc.items()}
    return pd.DataFrame(rows).T.astype(float).round(3).rename_axis("column").reset_index()


def summarize_z(
    z: pd.DataFrame,
    n_obs: pd.DataFrame,
    reliability: pd.DataFrame,
    models: dict[str, ContextBLUP],
    train: pd.DataFrame,
) -> pd.DataFrame:
    """후보별 인원·기록 수·신뢰도와, 미리 정해 둔 기준(30명 이상, 신뢰도 0.5 이상)을 통과했는지를 한 표로 모은다."""
    t = z_catalog().set_index("column").join(reliability.set_index("column"))
    t["n_players"] = z.notna().sum()
    t["median_records"] = n_obs.where(z.notna()).median()
    t["context_r2"] = pd.Series({f"{c}_blup": round(m.context_r2_, 3) for c, m in models.items()})
    t["r_with_snaps"] = pd.Series({c: round(float(z[c].corr(z["rookie_snaps_reg"], method="spearman")), 2) for c in z})
    t["status"] = np.select(
        [t["n_players"] < MIN_Z_PLAYERS, t["use"] == "참고", t["reliability"] >= config.CORE_MIN_RELIABILITY],
        ["제외 (인원 부족)", "참고용 (움직임)", "통과"], "잴 수 없음 (신뢰도 낮음)")
    # 선발 비율은 나눠서 잴 수 없어, 스냅 수와의 상관에서 거꾸로 추정한다: r(A, B)^2 <= 신뢰도(A) × 신뢰도(B)
    pos = train.set_index("nfl_id")["combine_position"].reindex(z.index)
    w = z[["career_start_rate", "rookie_snaps_reg"]]
    w = w - w.groupby(pos).transform("mean")
    low = float(w.corr().iloc[0, 1]) ** 2 / t.loc["rookie_snaps_reg", "reliability"]
    t.loc["career_start_rate", "status"] = f"통과 (간접 추정 {low:.2f})" if low >= config.CORE_MIN_RELIABILITY else "잴 수 없음 (신뢰도 낮음)"
    cols = ["family", "label", "use", "better", "n_players", "median_records", "reliability", "se", "reliability_sub", "null", "context_r2", "r_with_snaps", "status"]
    return t[cols].reset_index()


def overlapping_candidates(z: pd.DataFrame, min_abs_r: float = 0.8) -> pd.DataFrame:
    """순위 상관이 높은 후보 쌍. 후보 수는 많아도 실제로 다른 정보는 그보다 적다."""
    r = z.corr(method="spearman", min_periods=MIN_Z_PLAYERS)
    pair = r.where(np.triu(np.ones(r.shape, dtype=bool), 1)).stack().rename("spearman").rename_axis(["a", "b"]).reset_index()
    return pair[pair["spearman"].abs() >= min_abs_r].sort_values("spearman", ascending=False, key=abs).round(2).reset_index(drop=True)


def check_z_ignores_test(plays: pd.DataFrame, master: pd.DataFrame, seed: int = config.SEED) -> bool:
    """Test 선수의 경기 기록을 엉뚱한 값으로 바꿔도 Train의 Z가 그대로인지 확인한다."""
    test_ids = pd.read_csv(config.TEST_IDS_PATH)["nfl_id"]
    before = build_z_candidates(plays, master)[0]
    rng = np.random.default_rng(seed)
    p, m = plays.copy(), master.copy()
    hit, hit_m = p["nfl_id"].isin(test_ids), m["nfl_id"].isin(test_ids)
    for c in PLAY_METRICS:
        p.loc[hit, f"v_{c}"] = p.loc[hit, f"v_{c}"] * 5 + rng.normal(size=int(hit.sum()))
    for c in [*MOVEMENT, "rookie_snaps_reg"]:
        m[c] = m[c].astype(float)
        m.loc[hit_m, c] = m.loc[hit_m, c] * 3 + 100
    pd.testing.assert_frame_equal(before, build_z_candidates(p, m)[0])
    return True


def run_z_candidates(save: bool = True, n_rep: int = 50) -> dict[str, object]:
    """Z 후보 표와 신뢰도 표를 만들고 저장한다 (Train 선수만)."""
    config.ensure_dirs()
    games, _ = load_game_meta()
    master = pd.read_parquet(config.PROCESSED_FILES["master_player_table"])
    train = master[~master["nfl_id"].isin(pd.read_csv(config.TEST_IDS_PATH)["nfl_id"])]
    plays = load_rookie_plays(games, master.set_index("nfl_id"))
    z, n_obs, models = build_z_candidates(plays, master)
    peaks = pd.read_parquet(config.PROCESSED_FILES["game_play_peaks"])
    summary = summarize_z(z, n_obs, z_reliability(z, plays, peaks, models, train, n_rep=n_rep), models, train)
    overlap = overlapping_candidates(z)
    if save:
        z.rename_axis("nfl_id").reset_index().to_parquet(config.PROCESSED_DIR / "z_candidates_train.parquet", index=False)
        summary.to_csv(config.TABLES_DIR / "9_z_candidates.csv", index=False)
        overlap.to_csv(config.TABLES_DIR / "9_z_overlap.csv", index=False)
    passed = summary["status"].str.startswith("통과")
    print(f"[확인된 결과] Z 후보 {z.shape[1]}개 × Train {len(z)}명 | 기준 통과 {int(passed.sum())}개")
    return {"z": z, "n_obs": n_obs, "models": models, "summary": summary, "overlap": overlap, "plays": plays, "master": master}


if __name__ == "__main__":
    run_z_candidates()
