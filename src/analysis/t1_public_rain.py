"""공개 강우량계 실시간 강우 예보 실험 실행: 규칙 src/analysis/t1_public_rain_rules.py (docs/39). T1 설정(입력 60분, 10·30분 뒤), Ridge 만.
t1_oracle 과 같은 방식으로 t1_st.run_fold 를 graphs=() 로 부르고, 강우 특징에 앞으로 h 블록의 강우 열만 붙인다.
- ar_rain_fut  (M2F, 참고): 실제 미래 강우(상한, t1_oracle 과 같음)
- ar_rain_pers (M2P, 참고): 지속 예보, log1p(기점 블록 강우)를 h 개
- ar_rain_pub  (M2N, 주): 서울시 강우량계 48개소의 최근 3블록 강우로 예측한 앞으로 h 블록 강우(폴드마다 학습 구간으로만 학습)

실행: python -m src.analysis.t1_public_rain
출력: data/processed/gangnam2026_t1_public_rain_predictions.npz (재생성 가능, git 제외)
"""
import time

import numpy as np
import pandas as pd

from src.analysis import t1_st
from src.analysis.t1_oracle import future_rain_features
from src.analysis.t1_public_rain_rules import N_LAG
from src.analysis.t1_st_rules import HORIZONS
from src.analysis.t2_2026 import build_inputs, load_roles
from src.analysis.t2_loso import N_FOLDS, RIDGE_LAMBDA, _ridge, fold_slices
from src.data.clean_nodes import PROCESSED
from src.data.prepare_rainfall_2026 import OUT_GAUGE, OUT_NPZ as RAIN_NPZ

OUT_PRED = PROCESSED / "gangnam2026_t1_public_rain_predictions.npz"
NAMES = ("ar_rain", "ar_rain_fut", "ar_rain_pers", "ar_rain_pub")
H_MAX = max(HORIZONS)


def gauge_lag_features(values: np.ndarray, pos: np.ndarray, n_lag: int = N_LAG) -> np.ndarray:
    """values (S, G) mm/10분(NaN=결측), pos (B,) 기점 슬롯. 48개소 각각 기점 포함 최근 n_lag 블록의 log1p (B, G*n_lag). 결측·범위 밖 0."""
    v = np.nan_to_num(values, nan=0.0)
    cols = [np.where((pos - l >= 0)[:, None], v[np.clip(pos - l, 0, len(v) - 1)], 0.0) for l in range(n_lag)]
    return np.log1p(np.hstack(cols))


def future_targets(rain: np.ndarray, pos: np.ndarray, h: int = H_MAX) -> tuple[np.ndarray, np.ndarray]:
    """rain (S,) 한 강우량계. 기점 다음 블록부터 h 블록의 log1p (B, h)와 유효 여부(관측 있음, 격자 안)."""
    idx = pos[:, None] + np.arange(1, h + 1)[None, :]
    inside = idx < len(rain)
    r = rain[np.minimum(idx, len(rain) - 1)]
    ok = inside & np.isfinite(r)
    return np.log1p(np.where(ok, r, 0.0)), ok


def persistence_features(rain: np.ndarray, pos: np.ndarray, h: int) -> np.ndarray:
    """지속 예보: 기점 블록 강우(결측 0)가 h 블록 이어진다. (B, h) log1p."""
    r0 = np.nan_to_num(rain, nan=0.0)[pos]
    return np.repeat(np.log1p(r0)[:, None], h, axis=1)


def fit_public_forecast(X: np.ndarray, Y: np.ndarray, Yok: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """X (B, F) 48개소 특징, Y (B, H) 한 강우량계의 앞으로 강우 log1p. 슬롯 j 마다 기점·목표가 모두 학습 구간인 행으로 Ridge.
    반환: 모든 블록의 예측 (B, H), 0 미만은 0."""
    B, H = Y.shape
    out = np.zeros((B, H))
    for j in range(H):
        tm = np.zeros(B, bool)
        tm[: B - (j + 1)] = train_mask[j + 1:]
        rows = np.flatnonzero(train_mask & tm & Yok[:, j])
        out[:, j] = np.maximum(_ridge(X[rows], Y[rows, j], RIDGE_LAMBDA)(X), 0.0)
    return out


def run_experiment(inp: dict, nodes: list, tg: list, rain_npz, gauge_csv, out_path) -> None:
    """inp(t2_2026/t2_loso.build_inputs 형식), 예측 대상 인덱스 tg 로 M0·M2·M2F·M2P·M2N 예측을 만들어 out_path 에 저장한다."""
    B = inp["blk"].shape[0]
    z = np.load(rain_npz, allow_pickle=True)
    rt = pd.DatetimeIndex(z["times"])
    gids = [str(g) for g in z["gauge_ids"]]
    values = z["values"].astype(float)
    pos = rt.get_indexer(inp["bt"])
    if (pos < 0).any():
        raise ValueError("수위 블록 시각이 강우 격자에 없다")
    asg = pd.read_csv(gauge_csv, dtype={"gauge_id": str}).set_index("node_id").loc[nodes]
    gcol = [gids.index(asg.loc[n, "gauge_id"]) for n in nodes]
    X = gauge_lag_features(values, pos)
    ug = sorted(set(gcol))
    YY = {g: future_targets(values[:, g], pos) for g in ug}
    fixed = {h: {"ar_rain_fut": [np.hstack([rf, future_rain_features(values[:, g], pos, h)]) for rf, g in zip(inp["rain_feat"], gcol)],
                 "ar_rain_pers": [np.hstack([rf, persistence_features(values[:, g], pos, h)]) for rf, g in zip(inp["rain_feat"], gcol)]}
             for h in HORIZONS}
    print(f"노드 {len(nodes)}개, 예측 대상 {len(tg)}개, 블록 {B:,}개, 강우량계 {values.shape[1]}개소(예보 대상 {len(ug)}개)", flush=True)
    store = {n: [np.full((B, len(tg)), np.nan) for _ in HORIZONS] for n in ("persist", *NAMES)}
    rain_pub = np.full((B, len(tg), H_MAX), np.nan)          # 평가 구간 예보(mm/10분), 예보 정확도 참고용
    t0 = time.time()
    for f, (eval_idx, _, train_mask) in enumerate(fold_slices(B)):
        fc = {g: fit_public_forecast(X, *YY[g], train_mask) for g in ug}
        rain_pub[eval_idx] = np.stack([np.expm1(fc[gcol[j]][eval_idx]) for j in tg], axis=1)
        base, scale, _ = t1_st.run_fold(inp, tg, eval_idx, train_mask, graphs=())
        pn = {"persist": np.zeros_like(base["ar_rain"]), "ar_rain": base["ar_rain"],
              **{n: np.full_like(base["ar_rain"], np.nan) for n in NAMES[1:]}}
        for hc, h in enumerate(HORIZONS):
            feats = {**fixed[h], "ar_rain_pub": [np.hstack([rf, fc[g][:, :h]]) for rf, g in zip(inp["rain_feat"], gcol)]}
            for name, rfeat in feats.items():
                out, scale_h, _ = t1_st.run_fold({**inp, "rain_feat": rfeat}, tg, eval_idx, train_mask, graphs=())
                assert np.allclose(scale, scale_h)
                pn[name][:, :, hc] = out["ar_rain"][:, :, hc]
        t1_st.to_levels(pn, scale, eval_idx, tg, inp["blk"], store)
        print(f"  fold {f + 1}/{N_FOLDS} ({time.time() - t0:.0f}초)", flush=True)
    rain_true = np.stack([np.where(YY[gcol[j]][1], np.expm1(YY[gcol[j]][0]), np.nan) for j in tg], axis=1)
    rain_now = np.stack([values[pos, gcol[j]] for j in tg], axis=1)
    np.savez_compressed(out_path, bt=inp["bt"].to_numpy().astype("datetime64[s]"), nodes=np.array([nodes[j] for j in tg]),
                        horizons=np.array(HORIZONS), actual_m=inp["blk"][:, tg].astype(np.float32),
                        rain_true=rain_true.astype(np.float32), rain_pub=rain_pub.astype(np.float32), rain_now=rain_now.astype(np.float32),
                        **{f"pred_{n}_h{h}": store[n][hc].astype(np.float32) for n in store for hc, h in enumerate(HORIZONS)})
    print(f"저장: {out_path.name}", flush=True)


def main() -> None:
    roles = load_roles()
    nodes = roles["pool"]
    run_experiment(build_inputs(nodes), nodes, [nodes.index(n) for n in roles["targets"]], RAIN_NPZ, OUT_GAUGE, OUT_PRED)


if __name__ == "__main__":
    main()
