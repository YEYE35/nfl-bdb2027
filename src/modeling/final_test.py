"""[전체] 봉인된 Test 102명을 여는 **하나뿐인** 문 (D51).

Stage 6(회귀), Stage 7(분류), 5단계(선수 선별)의 최종 평가를 한 번에 실행한다. 따로 열면 먼저 본 결과에 맞춰
나머지 모델을 고칠 수 있기 때문이다.

- 등록되지 않은(None) 평가가 있으면 열리지 않는다. 5단계 평가는 2026-12-18에 등록했다 (eda.md D63).
- 여는 순간 `data/splits/test_opened.json`에 기록을 남기고, 기록이 있으면 다시 열리지 않는다. 실행이 중간에 멈춰도
  기록은 남는다. 그때는 팀이 함께 이유를 확인하고 `reports/eda.md`에 적은 뒤에만 기록을 지운다.
- 결과를 본 뒤에는 모델, 피처, Z를 고치지 않는다.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Callable

import pandas as pd

from src import config

LOG_PATH = config.SPLITS_DIR / "test_opened.json"
_is_open = False


def _finals(stage: int, key: str) -> dict[str, str]:
    """교차검증에서 정해 저장한 최종 모델 이름."""
    t = pd.read_csv(config.TABLES_DIR / f"{stage}_final_models.csv")
    return dict(zip(t[key], t["final_model"]))


def _regression() -> pd.DataFrame:
    from src.modeling import regression

    return regression.evaluate_on_test(_finals(6, "target"))


def _classification() -> pd.DataFrame:
    from src.modeling import classification

    return classification.evaluate_on_test(_finals(7, "task"))


def _selection() -> pd.DataFrame:
    from src.modeling import selection

    return selection.evaluate_on_test()


# 이름 -> 평가 함수
EVALUATIONS: dict[str, Callable[[], pd.DataFrame] | None] = {
    "6_regression": _regression,
    "7_classification": _classification,
    "16_selection": _selection,
}


def status() -> dict[str, object]:
    """봉인 상태와 아직 등록되지 않은 평가. Test 데이터는 읽지 않는다."""
    return {"opened": LOG_PATH.exists(), "not_ready": [k for k, f in EVALUATIONS.items() if f is None]}


def require_open() -> None:
    """각 단계의 `evaluate_on_test`가 맨 먼저 부른다. `open_test` 밖에서 부르면 멈춘다."""
    if not _is_open:
        raise RuntimeError("Test는 봉인 상태입니다. src/modeling/final_test.py의 open_test()로만 열 수 있습니다.")


def _preflight_check() -> None:
    """평가 실행 전 필수 파일이 모두 준비되었는지 점검한다. 누락 시 락 파일을 쓰기 전에 중단한다."""
    required = [
        config.PROCESSED_FILES["master_player_table"],
        config.TEST_IDS_PATH,
    ]
    if "6_regression" in EVALUATIONS and EVALUATIONS["6_regression"] is not None:
        required.append(config.TABLES_DIR / "6_final_models.csv")
    if "7_classification" in EVALUATIONS and EVALUATIONS["7_classification"] is not None:
        required.append(config.TABLES_DIR / "7_final_models.csv")
    missing = [p for p in required if not p.exists()]
    if missing:
        names = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Test 평가 전 필수 파일이 없어 중단했습니다(test_opened.json 미생성): {names}"
        )


def open_test(confirm: bool = False) -> dict[str, pd.DataFrame]:
    """세 단계의 최종 평가를 한 번에 실행하고 `reports/tables/*_test_result.csv`로 저장한다."""
    global _is_open
    s = status()
    if s["opened"]:
        raise RuntimeError(f"Test는 이미 열었습니다. 기록: {LOG_PATH}")
    if s["not_ready"]:
        raise RuntimeError(f"아직 등록되지 않은 평가가 있어 열 수 없습니다: {s['not_ready']}")
    if not confirm:
        raise RuntimeError("한 번 열면 되돌릴 수 없습니다. 팀이 합의한 뒤 confirm=True로 실행하세요.")
    _preflight_check()
    record = {"opened_at": datetime.now().isoformat(timespec="seconds"), "evaluations": list(EVALUATIONS), "finished": []}
    _is_open, out = True, {}
    try:
        for name, run in EVALUATIONS.items():
            out[name] = run()
            out[name].to_csv(config.TABLES_DIR / f"{name}_test_result.csv", index=False)
            record["finished"].append(name)
            LOG_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        _is_open = False
    return out
