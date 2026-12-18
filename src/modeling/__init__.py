"""NFL BDB 2027 모델링 패키지.

모듈 구성:
- regression.py : [컴바인 → 경기] Stage 6 회귀 — 루키 시즌 경기 내 운동능력 예측 (Train 안에서만 비교, Test 봉인)
- classification.py : [컴바인 → 커리어] Stage 7 분류 — 드래프트 티어 3클래스와 루키 주전 여부 (regression.py의 특징 집합과 비교 도구를 함께 쓴다)
- transfer.py : [컴바인 → 실전 움직임 → 실전 성과] Stage 8 — Y → Z 상관과 반박 검사, X → Z·Y → Z·X → Ŷ → Z 예측력 비교

주의: 폴더 이름을 `models`로 바꾸지 말 것 (.gitignore의 `models/` 규칙에 걸려 Git에서 빠진다).
"""
