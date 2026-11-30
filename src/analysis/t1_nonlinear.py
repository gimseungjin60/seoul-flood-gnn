"""비선형 모델 실험 실행: 규칙 src/analysis/t1_nonlinear_rules.py (docs/41). docs/39 설정에서 센서 쪽 모델만 Ridge → 그래디언트 부스팅.
특징 구성·학습 행·정규화는 t1_st.run_fold 의 Ridge 부분과 같다(같은 함수 사용). 공개 강우량계 예보는 t1_public_rain 과 같다.

실행: python -m src.analysis.t1_nonlinear    (약 10~20분)
출력: data/processed/gangnam2026_t1_nonlinear_predictions.npz (재생성 가능, git 제외)
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.analysis import t1_st
from src.analysis.t1_nonlinear_rules import EVENT_W, HGB_PARAMS
from src.analysis.t1_public_rain import fit_public_forecast, future_targets, gauge_lag_features
from src.analysis.t1_st_rules import HORIZONS, WINDOW
from src.analysis.t2_2026 import build_inputs, load_roles
from src.analysis.t2_gnn import event_weight_vector
from src.analysis.t2_loso import N_FOLDS, RIDGE_LAMBDA, _ridge, fold_slices, normalized_rise
from src.data.clean_nodes import PROCESSED
from src.data.prepare_rainfall_2026 import OUT_EVENTS, OUT_GAUGE, OUT_NPZ as RAIN_NPZ

OUT_PRED = PROCESSED / "gangnam2026_t1_nonlinear_predictions.npz"
NAMES = ("ar_rain", "ar_rain_pub", "hgb_rain", "hgb_rain_pub", "hgb_rain_pub_w")


def _hgb(X, y, w=None):
    m = HistGradientBoostingRegressor(**HGB_PARAMS)
    m.fit(X, y, sample_weight=w)
    return m.predict


def run_fold(inp, tg, eval_idx, train_mask, fc_by_node, w_event):
    """반환 {모델: (len(eval_idx), len(tg), H)} 정규화 변화, scale. t1_st.run_fold 의 Ridge 부분과 같은 특징·행."""
    blk, B = inp["blk"], inp["blk"].shape[0]
    R, scale = normalized_rise(blk, inp["how"], train_mask)
    val, obs = t1_st.history(R)
    y, yok = t1_st.targets(R)
    cur_ok = obs[:, :, -1] > 0
    train_t = np.array([t for t in range(WINDOW - 1, B - max(HORIZONS)) if all(train_mask[t + h] for h in (0, *HORIZONS))])
    out = {n: np.full((len(eval_idx), len(tg), len(HORIZONS)), np.nan) for n in NAMES}
    for c, j in enumerate(tg):
        f_self = t1_st.self_features(val, obs, j)
        f_rt = np.hstack([inp["rain_feat"][j], inp["time_feat"]])
        for hc, h in enumerate(HORIZONS):
            base = np.hstack([f_self, f_rt])
            pub = np.hstack([base, fc_by_node[j][:, :h]])
            rows = train_t[cur_ok[train_t, j] & yok[train_t, j, hc]]
            yt = y[rows, j, hc]
            out["ar_rain"][:, c, hc] = _ridge(base[rows], yt, RIDGE_LAMBDA)(base[eval_idx])
            out["ar_rain_pub"][:, c, hc] = _ridge(pub[rows], yt, RIDGE_LAMBDA)(pub[eval_idx])
            out["hgb_rain"][:, c, hc] = _hgb(base[rows], yt)(base[eval_idx])
            out["hgb_rain_pub"][:, c, hc] = _hgb(pub[rows], yt)(pub[eval_idx])
            out["hgb_rain_pub_w"][:, c, hc] = _hgb(pub[rows], yt, w_event[rows])(pub[eval_idx])
    return out, scale


def main() -> None:
    roles = load_roles()
    nodes = roles["pool"]
    inp = build_inputs(nodes)
    tg = [nodes.index(n) for n in roles["targets"]]
    B = inp["blk"].shape[0]
    z = np.load(RAIN_NPZ, allow_pickle=True)
    rt = pd.DatetimeIndex(z["times"])
    gids = [str(g) for g in z["gauge_ids"]]
    values = z["values"].astype(float)
    pos = rt.get_indexer(inp["bt"])
    asg = pd.read_csv(OUT_GAUGE, dtype={"gauge_id": str}).set_index("node_id").loc[nodes]
    gcol = [gids.index(asg.loc[n, "gauge_id"]) for n in nodes]
    X = gauge_lag_features(values, pos)
    ug = sorted({gcol[j] for j in tg})
    YY = {g: future_targets(values[:, g], pos) for g in ug}
    events = pd.read_csv(OUT_EVENTS, parse_dates=["start", "end"])
    w_event = event_weight_vector(inp["bt"], events, EVENT_W)
    print(f"예측 대상 {len(tg)}개, 블록 {B:,}개, 사건 가중 블록 {int((w_event > 1).sum()):,}개", flush=True)
    store = {n: [np.full((B, len(tg)), np.nan) for _ in HORIZONS] for n in ("persist", *NAMES)}
    t0 = time.time()
    for f, (eval_idx, _, train_mask) in enumerate(fold_slices(B)):
        fc = {g: fit_public_forecast(X, *YY[g], train_mask) for g in ug}
        out, scale = run_fold(inp, tg, eval_idx, train_mask, {j: fc[gcol[j]] for j in tg}, w_event)
        out["persist"] = np.zeros_like(out["ar_rain"])
        t1_st.to_levels(out, scale, eval_idx, tg, inp["blk"], store)
        print(f"  fold {f + 1}/{N_FOLDS} ({time.time() - t0:.0f}초)", flush=True)
    np.savez_compressed(OUT_PRED, bt=inp["bt"].to_numpy().astype("datetime64[s]"), nodes=np.array([nodes[j] for j in tg]),
                        horizons=np.array(HORIZONS), actual_m=inp["blk"][:, tg].astype(np.float32),
                        **{f"pred_{n}_h{h}": store[n][hc].astype(np.float32) for n in store for hc, h in enumerate(HORIZONS)})
    print(f"저장: {OUT_PRED.name}. 판정은 python -m src.analysis.t1_nonlinear_eval", flush=True)


if __name__ == "__main__":
    main()
