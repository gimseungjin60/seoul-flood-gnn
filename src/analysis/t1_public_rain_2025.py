"""공개 강우량계 예보 2025 재현 검증 실행: 규칙 src/analysis/t1_public_rain_2025_rules.py (docs/43).
방법은 t1_public_rain.run_experiment 그대로(docs/39). 입력만 2025 자료(센서 18개, 6~8월 전체, 강우량계 48개소)로 바꾼다.

실행: python -m src.analysis.t1_public_rain_2025
출력: data/processed/gangnam_t1_public_rain_2025_predictions.npz (재생성 가능, git 제외)
"""
import numpy as np
import pandas as pd

from src.analysis.spatial_signal import PAIR_CSV
from src.analysis.spatial_signal_profile_adjusted import hour_of_week
from src.analysis.t1_public_rain import run_experiment
from src.analysis.t2_loso import nowcast_rain_features, time_features
from src.data.assign_rain_gauges import OUT_CSV as ASSIGN_CSV, node_blocks
from src.data.clean_nodes import PROCESSED
from src.data.prepare_rainfall import OUT_EVENTS, OUT_NPZ as RAIN_NPZ
from src.data.prepare_station_timeseries import OUT_NPZ as SEWER_NPZ

OUT_PRED = PROCESSED / "gangnam_t1_public_rain_2025_predictions.npz"


def build_inputs_2025() -> dict:
    """t2_loso.build_inputs 와 같은 구성이되 test 구간을 자르지 않고 6~8월 전체를 쓴다."""
    s = np.load(SEWER_NPZ, allow_pickle=True)
    nodes = [str(x) for x in s["node_ids"]]
    blk = node_blocks(s["values"], s["mask"])
    bt = pd.DatetimeIndex(s["times"])[: len(blk) * 10][9::10]
    z = np.load(RAIN_NPZ, allow_pickle=True)
    rt = pd.DatetimeIndex(z["times"])
    gids = [str(g) for g in z["gauge_ids"]]
    pos = rt.get_indexer(bt)
    if (pos < 0).any():
        raise ValueError("수위 블록 라벨이 강우 격자에 없다")
    asg = pd.read_csv(ASSIGN_CSV, dtype={"gauge_id": str}).set_index("node_id").loc[nodes]
    rain_feat = [nowcast_rain_features(z["values"][:, gids.index(asg.loc[nd, "gauge_id"])].astype(float), pos) for nd in nodes]
    nid = {k: c for c, k in enumerate(nodes)}
    dist = np.zeros((len(nodes), len(nodes)))
    for r in pd.read_csv(PAIR_CSV).itertuples():
        dist[nid[r.node_a], nid[r.node_b]] = dist[nid[r.node_b], nid[r.node_a]] = r.road_dist_m
    ev = pd.read_csv(OUT_EVENTS, parse_dates=["start", "end"])
    return dict(nodes=nodes, blk=blk, bt=bt, rain_feat=rain_feat, time_feat=time_features(bt - pd.Timedelta(minutes=9)),
                how=hour_of_week(bt - pd.Timedelta(minutes=9)), dist=dist, events=ev)


def main() -> None:
    inp = build_inputs_2025()
    nodes = inp["nodes"]
    run_experiment(inp, nodes, list(range(len(nodes))), RAIN_NPZ, ASSIGN_CSV, OUT_PRED)


if __name__ == "__main__":
    main()
