"""강우 예보에 지난해(2025) 강우를 더하는 실험 실행: 규칙 src/analysis/t1_rain_pool_rules.py (docs/45).
수위 모델 쪽은 t1_public_rain 과 같다(t1_st.run_fold 의 Ridge, graphs=()). 바뀌는 것은 강우 예보 모델의 학습 행(과 참고 모델의 입력 길이)뿐이다.

실행: python -m src.analysis.t1_rain_pool
출력: data/processed/gangnam2026_t1_rain_pool_predictions.npz (재생성 가능, git 제외)
"""
import time

import numpy as np
import pandas as pd

from src.analysis import t1_st
from src.analysis.t1_oracle import future_rain_features
from src.analysis.t1_public_rain import H_MAX, future_targets, gauge_lag_features
from src.analysis.t1_public_rain_rules import N_LAG
from src.analysis.t1_rain_pool_rules import N_LAG_LONG
from src.analysis.t1_st_rules import HORIZONS
from src.analysis.t2_2026 import build_inputs, load_roles
from src.analysis.t2_loso import N_FOLDS, RIDGE_LAMBDA, _ridge, fold_slices
from src.data.clean_nodes import PROCESSED
from src.data.prepare_rainfall import OUT_NPZ as RAIN_NPZ_2025
from src.data.prepare_rainfall_2026 import OUT_GAUGE, OUT_NPZ as RAIN_NPZ

OUT_PRED = PROCESSED / "gangnam2026_t1_rain_pool_predictions.npz"
NAMES = ("ar_rain", "ar_rain_pub", "ar_rain_pub_pool", "ar_rain_pub_pool6", "ar_rain_fut")
VARIANTS = {"ar_rain_pub": (N_LAG, False), "ar_rain_pub_pool": (N_LAG, True), "ar_rain_pub_pool6": (N_LAG_LONG, True)}


def fit_forecast(X, Y, Yok, train_mask, extra=None) -> np.ndarray:
    """t1_public_rain.fit_public_forecast 와 같되, extra=(X2, Y2, Y2ok)가 있으면 그 행(지난해, 모두 학습용)을 학습에 더한다.
    반환: 모든 2026 블록의 예측 (B, H), 0 미만은 0."""
    B, H = Y.shape
    out = np.zeros((B, H))
    for j in range(H):
        tm = np.zeros(B, bool)
        tm[: B - (j + 1)] = train_mask[j + 1:]
        rows = np.flatnonzero(train_mask & tm & Yok[:, j])
        Xt, yt = X[rows], Y[rows, j]
        if extra is not None:
            X2, Y2, ok2 = extra
            Xt, yt = np.vstack([Xt, X2[ok2[:, j]]]), np.concatenate([yt, Y2[ok2[:, j], j]])
        out[:, j] = np.maximum(_ridge(Xt, yt, RIDGE_LAMBDA)(X), 0.0)
    return out


def main() -> None:
    roles = load_roles()
    nodes = roles["pool"]
    inp = build_inputs(nodes)
    tg = [nodes.index(n) for n in roles["targets"]]
    B = inp["blk"].shape[0]
    z = np.load(RAIN_NPZ, allow_pickle=True)
    z25 = np.load(RAIN_NPZ_2025, allow_pickle=True)
    if list(z["gauge_ids"]) != list(z25["gauge_ids"]):
        raise ValueError("2025·2026 강우량계 목록이 다르다")
    gids = [str(g) for g in z["gauge_ids"]]
    values, v25 = z["values"].astype(float), z25["values"].astype(float)
    pos = pd.DatetimeIndex(z["times"]).get_indexer(inp["bt"])
    pos25 = np.arange(len(v25))
    asg = pd.read_csv(OUT_GAUGE, dtype={"gauge_id": str}).set_index("node_id").loc[nodes]
    gcol = [gids.index(asg.loc[n, "gauge_id"]) for n in nodes]
    ug = sorted(set(gcol))
    X = {L: gauge_lag_features(values, pos, L) for L in (N_LAG, N_LAG_LONG)}
    X25 = {L: gauge_lag_features(v25, pos25, L) for L in (N_LAG, N_LAG_LONG)}
    YY = {g: future_targets(values[:, g], pos) for g in ug}
    YY25 = {g: future_targets(v25[:, g], pos25) for g in ug}
    print(f"예측 대상 {len(tg)}개, 블록 {B:,}개, 2025 강우 학습 행 {len(v25):,}개", flush=True)
    store = {n: [np.full((B, len(tg)), np.nan) for _ in HORIZONS] for n in ("persist", *NAMES)}
    rain_fc = {v: np.full((B, len(tg), H_MAX), np.nan) for v in VARIANTS}
    t0 = time.time()
    for f, (eval_idx, _, train_mask) in enumerate(fold_slices(B)):
        fc = {v: {g: fit_forecast(X[L], *YY[g], train_mask, (X25[L], *YY25[g]) if pool else None) for g in ug}
              for v, (L, pool) in VARIANTS.items()}
        for v in VARIANTS:
            rain_fc[v][eval_idx] = np.stack([np.expm1(fc[v][gcol[j]][eval_idx]) for j in tg], axis=1)
        base, scale, _ = t1_st.run_fold(inp, tg, eval_idx, train_mask, graphs=())
        pn = {"persist": np.zeros_like(base["ar_rain"]), "ar_rain": base["ar_rain"],
              **{n: np.full_like(base["ar_rain"], np.nan) for n in NAMES[1:]}}
        for hc, h in enumerate(HORIZONS):
            feats = {v: [np.hstack([rf, fc[v][g][:, :h]]) for rf, g in zip(inp["rain_feat"], gcol)] for v in VARIANTS}
            feats["ar_rain_fut"] = [np.hstack([rf, future_rain_features(values[:, g], pos, h)]) for rf, g in zip(inp["rain_feat"], gcol)]
            for name, rfeat in feats.items():
                out, scale_h, _ = t1_st.run_fold({**inp, "rain_feat": rfeat}, tg, eval_idx, train_mask, graphs=())
                assert np.allclose(scale, scale_h)
                pn[name][:, :, hc] = out["ar_rain"][:, :, hc]
        t1_st.to_levels(pn, scale, eval_idx, tg, inp["blk"], store)
        print(f"  fold {f + 1}/{N_FOLDS} ({time.time() - t0:.0f}초)", flush=True)
    rain_true = np.stack([np.where(YY[gcol[j]][1], np.expm1(YY[gcol[j]][0]), np.nan) for j in tg], axis=1)
    np.savez_compressed(OUT_PRED, bt=inp["bt"].to_numpy().astype("datetime64[s]"), nodes=np.array([nodes[j] for j in tg]),
                        horizons=np.array(HORIZONS), actual_m=inp["blk"][:, tg].astype(np.float32), rain_true=rain_true.astype(np.float32),
                        **{f"rain_{v}": a.astype(np.float32) for v, a in rain_fc.items()},
                        **{f"pred_{n}_h{h}": store[n][hc].astype(np.float32) for n in store for hc, h in enumerate(HORIZONS)})
    print(f"저장: {OUT_PRED.name}. 판정은 python -m src.analysis.t1_rain_pool_eval", flush=True)


if __name__ == "__main__":
    main()
