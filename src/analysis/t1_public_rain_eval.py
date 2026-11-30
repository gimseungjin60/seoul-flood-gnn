"""공개 강우량계 실시간 강우 예보 판정: 규칙 src/analysis/t1_public_rain_rules.py 의 U1·U2만 판정하고 나머지는 참고로 보고한다.
결과를 보기 전에 작성(2026-11-30). 표 형식은 t1_oracle_eval 과 같다.

실행: python -m src.analysis.t1_public_rain_eval   (먼저 python -m src.analysis.t1_public_rain)
출력: data/processed/gangnam2026_t1_public_rain_report.txt, gangnam2026_t1_public_rain_ci.csv
"""
import numpy as np
import pandas as pd

from src.analysis import t1_warning
from src.analysis.t1_nbr_eval import event_error_sums
from src.analysis.t1_oracle_eval import warning_models
from src.analysis.t1_public_rain import OUT_PRED
from src.analysis.t1_public_rain_rules import FREEZE_DATE, MAIN_H, THRESH, u1_verdict, u2_verdict
from src.analysis.t1_st_rules import HORIZONS
from src.analysis.t1_warning_rules import REF_THRESH, csi
from src.analysis.t2_2026_rules import BOOT_SEED, N_BOOT
from src.analysis.t2_loso import event_blocks
from src.analysis.t2_loso_bootstrap import bootstrap, ci, macro_mae
from src.data.clean_nodes import PROCESSED
from src.data.prepare_rainfall_2026 import OUT_EVENTS

OUT_REPORT = PROCESSED / "gangnam2026_t1_public_rain_report.txt"
OUT_CI = PROCESSED / "gangnam2026_t1_public_rain_ci.csv"
MODELS = ("persist", "ar_rain", "ar_rain_pers", "ar_rain_pub", "ar_rain_fut")
LABEL = {"persist": "M0 직전 값", "ar_rain": "M2 자기 이력+강우", "ar_rain_pers": "M2P +지속 예보", "ar_rain_pub": "M2N +공개 강우량계 예보",
         "ar_rain_fut": "M2F +실제 미래 강우(상한)"}


def recovered(m2: float, mn: float, mf: float) -> float:
    """상한 대비 되찾은 비율 (M2 − M2N) / (M2 − M2F). 상한 이득이 0 이면 NaN."""
    return (m2 - mn) / (m2 - mf) if m2 != mf else float("nan")


def main(pred_path=OUT_PRED, events_csv=OUT_EVENTS, eval_only: bool = True, verdicts=(u1_verdict, u2_verdict), tags=("U1", "U2"),
         title: str | None = None, report=OUT_REPORT, ci_csv=OUT_CI) -> None:
    """기본값은 2026(docs/39). 2025 재현 검증(docs/43)은 t1_public_rain_2025_eval 이 인자만 바꿔 부른다."""
    v1, v2 = verdicts
    z = np.load(pred_path, allow_pickle=True)
    bt = pd.DatetimeIndex(z["bt"])
    events = pd.read_csv(events_csv, parse_dates=["start", "end"])
    if eval_only:
        events = events[events.is_eval].reset_index(drop=True)
    ev = event_blocks(bt, events)
    actual = z["actual_m"].astype(float)
    k = {m: i for i, m in enumerate(MODELS)}
    rows = []
    title = title or f"공개 강우량계 실시간 강우 예보 실험 (규칙 고정 {FREEZE_DATE}, docs/39). 서울시 강남구 2026"
    L = [f"{title} 예측 대상 {actual.shape[1]}개, 이벤트 {len(ev)}개 복원추출 {N_BOOT}회", ""]
    for h in sorted(HORIZONS, reverse=True):
        pred = {m: z[f"pred_{m}_h{h}"].astype(float) for m in MODELS}
        S, N = event_error_sums(pred, actual, ev, MODELS)
        point, _ = macro_mae(S, N, np.ones((1, len(ev))))
        boot, _ = bootstrap(S, N, N_BOOT, BOOT_SEED)
        main = h == MAIN_H
        L.append(f"[{'판정' if main else '참고'}: {h * 10}분 뒤, 이벤트 MAE] 유효 표본 {int(N.sum())}")
        for m in MODELS:
            lo, hi = ci(boot[:, k[m]])
            L.append(f"  {LABEL[m]:<20} {point[0, k[m]] * 1000:7.2f} [{lo * 1000:.2f}, {hi * 1000:.2f}]")
            rows.append(dict(stat=f"h{h}_mae_{m}", point_mm=point[0, k[m]] * 1000, lo_mm=lo * 1000, hi_mm=hi * 1000))
        for a, tag in (("ar_rain_pub", tags[0]), ("ar_rain_pers", "참고"), ("ar_rain_fut", "참고")):
            lo, hi = ci(boot[:, k[a]] - boot[:, k["ar_rain"]])
            dd = point[0, k[a]] - point[0, k["ar_rain"]]
            L.append(f"  {tag if main else '참고'} {LABEL[a]} − M2: {dd * 1000:+.2f} mm [{lo * 1000:+.2f}, {hi * 1000:+.2f}]"
                     + (f"  → {v1(lo, hi)}" if main and tag == tags[0] else ""))
            rows.append(dict(stat=f"h{h}_diff_{a}_minus_ar_rain", point_mm=dd * 1000, lo_mm=lo * 1000, hi_mm=hi * 1000))
        p = point[0]
        L.append(f"  참고 상한 대비 되찾은 비율(MAE): M2N {recovered(p[k['ar_rain']], p[k['ar_rain_pub']], p[k['ar_rain_fut']]):.0%}, "
                 f"M2P {recovered(p[k['ar_rain']], p[k['ar_rain_pers']], p[k['ar_rain_fut']]):.0%}")
        L.append("")
    with warning_models(MODELS):
        for h_blk, thresh, main in [(MAIN_H, THRESH, True), (1, THRESH, False), (MAIN_H, REF_THRESH, False), (1, REF_THRESH, False)]:
            C, n_none = t1_warning.counts(z, h_blk, thresh, bt, events)
            tot = C.sum(0)
            point = np.array([csi(*tot[i]) for i in range(len(MODELS))])
            bs = t1_warning.boot_csi(C)
            L.append(f"[{'판정' if main else '참고'}: {h_blk * 10}분 뒤, {thresh:.0f} mm 첫 도달 감지] 도달 사례 {int(tot[0, 1])}개, "
                     f"비도달 사례 {int(n_none.sum())}개")
            for m in MODELS:
                i = k[m]
                L.append(f"  {LABEL[m]:<20} CSI {point[i]:.3f}  맞힘 {int(tot[i, 0])}/{int(tot[i, 1])}  헛경보 {int(tot[i, 2])}/{int(n_none.sum())}")
                rows.append(dict(stat=f"h{h_blk}_t{thresh:.0f}_hits_{m}", point_mm=tot[i, 0], lo_mm=np.nan, hi_mm=np.nan))
            for a, tag in (("ar_rain_pub", tags[1]), ("ar_rain_pers", "참고")):
                lo, hi = np.nanpercentile(bs[:, k[a]] - bs[:, k["ar_rain"]], [2.5, 97.5])
                L.append(f"  {tag if main else '참고'} CSI {LABEL[a]} − M2: {point[k[a]] - point[k['ar_rain']]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                         + (f"  → {v2(lo, hi)}" if main and tag == tags[1] else ""))
            L.append("")
    # 참고: 강우 예보 자체의 정확도(이벤트 구간 기점, 앞으로 30분 누적 강우, 센서별 최근접 강우량계)
    inev = np.zeros(len(bt), bool)
    for _, idx in ev:
        inev[idx] = True
    tru = z["rain_true"][:, :, :MAIN_H].astype(float).sum(-1)
    pub = z["rain_pub"][:, :, :MAIN_H].astype(float).sum(-1)
    now = np.nan_to_num(z["rain_now"].astype(float)) * MAIN_H
    ok = inev[:, None] & np.isfinite(tru) & np.isfinite(pub)
    L.append(f"[참고: 강우 예보 정확도] 이벤트 구간 기점, 앞으로 {MAIN_H * 10}분 누적 강우(mm), 표본 {int(ok.sum())}")
    for name, f in (("0 예보(비 안 옴)", np.zeros_like(tru)), ("지속 예보", now), ("공개 강우량계 예보", pub)):
        L.append(f"  {name:<14} MAE {np.abs(f - tru)[ok].mean():.2f} mm, 상관 {np.corrcoef(f[ok], tru[ok])[0, 1] if f[ok].std() > 0 else float('nan'):+.2f}")
    big = ok & (tru >= 10)
    L.append(f"  앞으로 {MAIN_H * 10}분 10 mm 이상 내린 표본 {int(big.sum())}개: 평균 실제 {tru[big].mean():.1f} mm, 지속 예보 {now[big].mean():.1f} mm, "
             f"공개 강우량계 예보 {pub[big].mean():.1f} mm")
    report.write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(ci_csv, index=False, encoding="utf-8-sig")
    print("\n".join(L))


if __name__ == "__main__":
    main()
