"""실행: python -m tests.test_t1_public_rain  (pytest로도 실행 가능)
공개 강우량계 예보 테스트: 예보 입력은 기점 이전·기점 블록만 쓰고(미래 누수 없음), 목표는 t+1..t+h, 예보 학습은 학습 구간만 쓴다."""
import numpy as np

from src.analysis.t1_public_rain import fit_public_forecast, future_targets, gauge_lag_features, persistence_features
from src.analysis.t1_public_rain_eval import recovered
from src.analysis.t1_public_rain_rules import u1_verdict, u2_verdict


def test_lag_features_no_future():
    v = np.arange(40, dtype=float).reshape(20, 2)              # 슬롯 s, 강우량계 g 값 = 2s+g
    v[4, 1] = np.nan
    X = gauge_lag_features(v, np.array([5, 1]), n_lag=3)
    assert X.shape == (2, 6)
    assert np.allclose(np.expm1(X[0]), [10, 11, 8, 0, 6, 7])    # 슬롯 5,4,3 (결측 0), 6 이후 없음
    assert np.allclose(np.expm1(X[1]), [2, 3, 0, 1, 0, 0])      # 슬롯 0 이전은 0


def test_future_targets_window():
    rain = np.arange(10, dtype=float)
    rain[6] = np.nan
    Y, ok = future_targets(rain, np.array([4, 8]), 3)
    assert np.allclose(np.expm1(Y[0]), [5, 0, 7]) and ok[0].tolist() == [True, False, True]
    assert np.allclose(np.expm1(Y[1]), [9, 0, 0]) and ok[1].tolist() == [True, False, False]
    assert np.allclose(np.expm1(persistence_features(rain, np.array([4]), 3)), [[4, 4, 4]])


def test_forecast_uses_train_only():
    rng = np.random.default_rng(0)
    B = 200
    X = rng.normal(size=(B, 3))
    Y = np.abs(X[:, :1]) * np.ones((1, 2))
    tm = np.zeros(B, bool)
    tm[:100] = True
    Y2 = Y.copy()
    Y2[100:] = 1e6                                             # 평가 구간 목표를 바꿔도 예보는 같아야 한다
    ok = np.ones_like(Y, bool)
    a, b = fit_public_forecast(X, Y, ok, tm), fit_public_forecast(X, Y2, ok, tm)
    assert np.allclose(a, b) and (a >= 0).all()


def test_verdicts_and_ratio():
    assert u1_verdict(-2, -1) == "공개 강우 예보로 오차가 줄어듦" and u1_verdict(-1, 1) == "구분 불가"
    assert u2_verdict(0.05, 0.2) == "공개 강우 예보로 큰 상승을 더 잡음" and u2_verdict(-0.1, 0.1) == "구분 불가"
    assert abs(recovered(22.0, 21.0, 18.0) - 0.25) < 1e-12 and np.isnan(recovered(1.0, 1.0, 1.0))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
