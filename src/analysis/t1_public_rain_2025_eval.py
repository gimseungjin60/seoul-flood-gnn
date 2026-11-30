"""공개 강우량계 예보 2025 재현 판정: 규칙 src/analysis/t1_public_rain_2025_rules.py 의 Y1·Y2. 표 형식·계산은 t1_public_rain_eval 과 같다.
결과를 보기 전에 작성(2026-11-30).

실행: python -m src.analysis.t1_public_rain_2025_eval   (먼저 python -m src.analysis.t1_public_rain_2025)
출력: data/processed/gangnam_t1_public_rain_2025_report.txt, gangnam_t1_public_rain_2025_ci.csv
"""
from src.analysis import t1_public_rain_eval
from src.analysis.t1_public_rain_2025 import OUT_PRED
from src.analysis.t1_public_rain_2025_rules import FREEZE_DATE, y1_verdict, y2_verdict
from src.data.clean_nodes import PROCESSED
from src.data.prepare_rainfall import OUT_EVENTS

OUT_REPORT = PROCESSED / "gangnam_t1_public_rain_2025_report.txt"
OUT_CI = PROCESSED / "gangnam_t1_public_rain_2025_ci.csv"


def main() -> None:
    t1_public_rain_eval.main(OUT_PRED, OUT_EVENTS, eval_only=False, verdicts=(y1_verdict, y2_verdict), tags=("Y1", "Y2"),
                             title=f"공개 강우량계 예보 2025 재현 검증 (규칙 고정 {FREEZE_DATE}, docs/43). 서울시 강남구 2025",
                             report=OUT_REPORT, ci_csv=OUT_CI)


if __name__ == "__main__":
    main()
