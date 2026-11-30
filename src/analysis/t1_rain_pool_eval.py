"""강우 예보에 지난해 자료를 더하는 실험 판정: 규칙 src/analysis/t1_rain_pool_rules.py 의 P1·P2. 결과를 보기 전에 작성(2026-11-30).

실행: python -m src.analysis.t1_rain_pool_eval   (먼저 python -m src.analysis.t1_rain_pool)
출력: data/processed/gangnam2026_t1_rain_pool_report.txt, gangnam2026_t1_rain_pool_ci.csv
"""
import numpy as np
import pandas as pd

from src.analysis import t1_warning
from src.analysis.t1_nbr_eval import event_error_sums
from src.analysis.t1_oracle_eval import warning_models
from src.analysis.t1_public_rain import OUT_PRED as PUB_PRED
from src.analysis.t1_rain_pool import OUT_PRED, VARIANTS
from src.analysis.t1_rain_pool_rules import FREEZE_DATE, MAIN_H, THRESH, p1_verdict, p2_verdict
from src.analysis.t1_st_rules import HORIZONS
from src.analysis.t1_warning_rules import REF_THRESH, csi
from src.analysis.t2_2026_rules import BOOT_SEED, N_BOOT
from src.analysis.t2_loso import event_blocks
from src.analysis.t2_loso_bootstrap import bootstrap, ci, macro_mae
from src.data.clean_nodes import PROCESSED
from src.data.prepare_rainfall_2026 import OUT_EVENTS

OUT_REPORT = PROCESSED / "gangnam2026_t1_rain_pool_report.txt"
OUT_CI = PROCESSED / "gangnam2026_t1_rain_pool_ci.csv"
MODELS = ("persist", "ar_rain", "ar_rain_pub", "ar_rain_pub_pool", "ar_rain_pub_pool6", "ar_rain_fut")
LABEL = {"persist": "M0 직전 값", "ar_rain": "M2 기존", "ar_rain_pub": "M2N 공개 예보(2026만)", "ar_rain_pub_pool": "M2NP +2025 강우 학습",
         "ar_rain_pub_pool6": "M2NP6 +입력 60분", "ar_rain_fut": "M2F 실제 미래 강우(상한)"}
DIFFS = [("ar_rain_pub_pool", "ar_rain_pub", "주"), ("ar_rain_pub_pool6", "ar_rain_pub", "참고"), ("ar_rain_pub_pool", "ar_rain", "참고")]


def main() -> None:
    z = np.load(OUT_PRED, allow_pickle=True)
    bt = pd.DatetimeIndex(z["bt"])
    events = pd.read_csv(OUT_EVENTS, parse_dates=["start", "end"])
    events = events[events.is_eval].reset_index(drop=True)
    ev = event_blocks(bt, events)
    actual = z["actual_m"].astype(float)
    k = {m: i for i, m in enumerate(MODELS)}
    rows = []
    L = [f"강우 예보에 2025 강우를 더하는 실험 (규칙 고정 {FREEZE_DATE}, docs/45). 서울시 강남구 2026 예측 대상 {actual.shape[1]}개, "
         f"이벤트 {len(ev)}개 복원추출 {N_BOOT}회", ""]
    if PUB_PRED.exists():
        p = np.load(PUB_PRED, allow_pickle=True)
        d = max(np.nanmax(np.abs(p[f"pred_{m}_h{h}"].astype(float) - z[f"pred_{m}_h{h}"].astype(float))) for h in HORIZONS
                for m in ("ar_rain", "ar_rain_pub", "ar_rain_fut"))
        L += [f"[확인] 다시 만든 M2·M2N·M2F 와 docs/40 의 최대 차이 {d * 1000:.4f} mm", ""]
    for h in sorted(HORIZONS, reverse=True):
        pred = {m: z[f"pred_{m}_h{h}"].astype(float) for m in MODELS}
        S, N = event_error_sums(pred, actual, ev, MODELS)
        point, _ = macro_mae(S, N, np.ones((1, len(ev))))
        boot, _ = bootstrap(S, N, N_BOOT, BOOT_SEED)
        main = h == MAIN_H
        L.append(f"[{'판정' if main else '참고'}: {h * 10}분 뒤, 이벤트 MAE] 유효 표본 {int(N.sum())}")
        for m in MODELS:
            lo, hi = ci(boot[:, k[m]])
            L.append(f"  {LABEL[m]:<22} {point[0, k[m]] * 1000:7.2f} [{lo * 1000:.2f}, {hi * 1000:.2f}]")
            rows.append(dict(stat=f"h{h}_mae_{m}", value=point[0, k[m]] * 1000, lo=lo * 1000, hi=hi * 1000))
        for a, b, tag in DIFFS:
            lo, hi = ci(boot[:, k[a]] - boot[:, k[b]])
            dd = point[0, k[a]] - point[0, k[b]]
            t = "P2" if (main and tag == "주") else "참고"
            L.append(f"  {t} {LABEL[a]} − {LABEL[b]}: {dd * 1000:+.2f} mm [{lo * 1000:+.2f}, {hi * 1000:+.2f}]"
                     + (f"  → {p2_verdict(lo, hi)}" if t == "P2" else ""))
            rows.append(dict(stat=f"h{h}_mae_diff_{a}_minus_{b}", value=dd * 1000, lo=lo * 1000, hi=hi * 1000))
        L.append("")
    with warning_models(MODELS):
        for h_blk, thresh, main in [(MAIN_H, THRESH, True), (1, THRESH, False), (MAIN_H, REF_THRESH, False)]:
            C, n_none = t1_warning.counts(z, h_blk, thresh, bt, events)
            tot = C.sum(0)
            point = np.array([csi(*tot[i]) for i in range(len(MODELS))])
            bs = t1_warning.boot_csi(C)
            L.append(f"[{'판정' if main else '참고'}: {h_blk * 10}분 뒤, {thresh:.0f} mm 첫 도달 감지] 도달 사례 {int(tot[0, 1])}개, "
                     f"비도달 사례 {int(n_none.sum())}개")
            for m in MODELS:
                i = k[m]
                L.append(f"  {LABEL[m]:<22} CSI {point[i]:.3f}  맞힘 {int(tot[i, 0])}/{int(tot[i, 1])}  헛경보 {int(tot[i, 2])}/{int(n_none.sum())}")
                rows.append(dict(stat=f"h{h_blk}_t{thresh:.0f}_hits_{m}", value=tot[i, 0], lo=np.nan, hi=np.nan))
                rows.append(dict(stat=f"h{h_blk}_t{thresh:.0f}_false_{m}", value=tot[i, 2], lo=np.nan, hi=np.nan))
            for a, b, tag in DIFFS:
                lo, hi = np.nanpercentile(bs[:, k[a]] - bs[:, k[b]], [2.5, 97.5])
                t = "P1" if (main and tag == "주") else "참고"
                L.append(f"  {t} CSI {LABEL[a]} − {LABEL[b]}: {point[k[a]] - point[k[b]]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                         + (f"  → {p1_verdict(lo, hi)}" if t == "P1" else ""))
            L.append("")
    inev = np.zeros(len(bt), bool)
    for _, idx in ev:
        inev[idx] = True
    tru = z["rain_true"][:, :, :MAIN_H].astype(float).sum(-1)
    L.append(f"[참고: 강우 예보 정확도] 이벤트 구간 기점, 앞으로 {MAIN_H * 10}분 누적 강우(mm)")
    for v in VARIANTS:
        f = z[f"rain_{v}"][:, :, :MAIN_H].astype(float).sum(-1)
        ok = inev[:, None] & np.isfinite(tru) & np.isfinite(f)
        big = ok & (tru >= 10)
        L.append(f"  {LABEL[v]:<22} MAE {np.abs(f - tru)[ok].mean():.2f} mm, 상관 {np.corrcoef(f[ok], tru[ok])[0, 1]:+.2f}, "
                 f"10 mm 이상 {int(big.sum())}개: 실제 평균 {tru[big].mean():.1f} mm, 예보 평균 {f[big].mean():.1f} mm")
        rows.append(dict(stat=f"rain_big_mean_{v}", value=f[big].mean(), lo=np.nan, hi=np.nan))
    OUT_REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_CI, index=False, encoding="utf-8-sig")
    print("\n".join(L))


if __name__ == "__main__":
    main()
