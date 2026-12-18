"""NFL BDB 2027 전처리 및 피처 추출 패키지.

모듈 구성:
- combine_fe.py    : [컴바인 단독] 정제, 이상치, 결측 구제(스킬 드릴), 3축 운동학, 40야드 F-V 피처
- game_targets.py  : [경기 단독] 2GB 청크 스트리밍, 절대 폭발력 + 시즌 코호트 상대 우위 타깃
- preprocessing.py : [컴바인+경기 통합] 마스터 테이블, 층화 분할, 결측/스케일링 비교, 누수 방지 Pipeline
- archetypes.py    : [컴바인 단독 · 비지도] 40야드 FPCA·군집 아키타입·임베딩·이상치 보고 (Train-fit)
"""
