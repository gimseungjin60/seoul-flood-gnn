# seoul-flood-gnn

그래프 신경망(GNN) 기반 서울시 하수관로 침수 위험 예측 시스템 (현재 구현·검증 범위: 서울시 강남구 — 2025년 센서 18개, 2026년 평가 대상 센서 17개 + 이웃 후보 31개)

## 1. 프로젝트 소개

서울시 하수관로 수위 센서는 일부 지점에만 설치되어 있어 센서가 없는 곳의 수위와 침수 위험을 직접 알기 어렵다.
기존 센서의 수위 데이터와 주변 환경 데이터를 이용해 지점 간 공간 관계를 그래프로 구성하고,
GNN으로 센서가 없는 지점의 수위를 예측한 뒤 위험도를 지도에 표시한다.

| 팀원 | 담당 |
|---|---|
| 최진호 | 도로망/근접 그래프 구축, GNN 모델링(가림-맞히기 메시지 전달), 강수량 결합, 센서 가리기(LOSO) 실험, 평가, DEM(예정) |
| 김승진 | 원본 데이터 관리, 지점 데이터 정제/검증, Kakao 좌표 확보, Streamlit + Folium 대시보드, 위험도 시각화 |

## 2. 현재 개발 단계: 시공간 GNN 단기 예측 판정 완료(그래프 효과 없음, 미래 강우가 핵심), 경보형·침수 자료·사건 초반 예측 점검, 대시보드 실시간/재생

| 단계 | 실습일지 | 내용 | 상태 |
|---|---|---|---|
| 1 | 6주차 이전 | 원본 다운로드·관리, 지점 추출·정제, 자치구 코드 1차 검증 | 완료 |
| 2 | 6주차 (10/5~10/11) | 위치정보 매칭·품질 검증, 대상 자치구(강남) 선정, 지오코딩 입력 준비 | 완료 |
| 3 | 7주차 (10/12~10/18) | 좌표 확보(18/20)·검증, 도로망, 공간 그래프, 1분 시계열(18노드), 예측 데이터셋, 기준 모델, 그림 4종 | 완료 |
| 4 | 9주차 | 공간 신호 진단, 강수량 정렬·강우 효과, T2 센서 하나 가리고 맞히기(LOSO) 진단·부트스트랩·민감도, **T2 GNN 구현·판정(구분 불가)**, 중간발표 자료 | 완료 |
| 5 | 9주차 | 2026-06~08 수위 확보(2026-11-01), 품질 규칙·센서 선정, 판정 규칙 사전 고정([docs/11](docs/11_2026_recomparison_rules.md)), 좌표·도로거리, 강우, 기준 모델·GNN 재비교 → **구분 불가**([docs/13](docs/13_2026_recomparison_result.md)) | 완료 |
| 6 | 11주차 (11/9~11/15) | 배수분구 소속 문의(받을 수 없음), 그래프 보완 실험 G1 고도 방향·G2 랜덤 대조군(규칙 사전 고정 [docs/14](docs/14_graph_alternatives_rules.md)) → **도로거리 구조 기여 없음, 고도 방향은 더 나쁨**([docs/15](docs/15_graph_alternatives_result.md)), 평소 대비 상승 단계 확정([docs/16](docs/16_rise_levels.md)), 대시보드 뼈대, 시공간 GNN 단기 예측 판정(30분 뒤 구분 불가 [docs/19](docs/19_t1_st_gnn_result.md), 60분 뒤 GNN이 넘음 [docs/28](docs/28_t1_long_result.md)), 센서 간 시차·고도([docs/21](docs/21_lead_lag_result.md), [docs/23](docs/23_lead_elev_result.md)), 큰 상승 30분 전 감지([docs/25](docs/25_t1_warning_result.md)), 연결 학습 GNN([docs/29](docs/29_t1_adapt_result.md)), 이웃 없는 GNN·시드 재현([docs/31](docs/31_t1_nbr_result.md)), 미래 강우 상한([docs/33](docs/33_t1_oracle_result.md)), 강우 강도별·센서별 과거 강우 반응([docs/34](docs/34_rain_vs_rise.md), [docs/35](docs/35_rain_response.md)), 경보형 평가·침수예상도 겹치기([docs/36](docs/36_alert_and_flood.md)), 실제 침수 피해(침수흔적도 2025, [docs/37](docs/37_real_flood_t4.md)), 사건 초반 최대 상승 예측 T5(사전 규칙 미통과, [docs/38](docs/38_peak_prediction.md)), 대시보드 실시간/재생 두 모드 | 진행 중 |
| 다음 | | 최종발표 준비: 한 것과 한계 정리는 [docs/47](docs/47_final_summary.md), 발표 자료·기말보고서 원본은 [docs/presentation/final](docs/presentation/final/README.md), 이어서 할 일은 [docs/18](docs/18_week11_status.md) | 진행 중 |

- 대상(2025): 서울시 강남구 센서 18개(하수관로 수위) × 2025-06-01~08-31 (1분 간격, 132,480스텝). 20개 대상 지점 중 23-0011(NOT_FOUND), 23-0018(MULTIPLE)은 좌표를 만들지 않고 제외했다. 23-0007, 23-0014는 시설 위치 대용 좌표다.
- 대상(2026): 강남구 센서 116개 중 품질 규칙(오류 코드 −1, 시스템 이상 구간)과 커버리지 기준으로 평가 대상 17개(연속 기록) + 이웃 후보 31개(주기적으로 끊기는 센서 포함)를 골랐다. 좌표 검증 실패 5개, 이상 점프 1개는 제외 → [docs/11](docs/11_2026_recomparison_rules.md), [data/README.md](data/README.md).
- 기준 모델(test, m): h=10분 MAE 0.0073(persistence) / 0.0072(Ridge AR), h=30분 MAE 0.0106 / 0.0102. **개선 폭이 작다.** 평균 오차는 평상시 값이 지배하므로 성능 근거로 쓰지 않는다.
- 강우 효과(선형 Ridge): 강우 특징을 더해도 사전 기준(test 전체 MAE 5%↑, 이벤트 MAE 10%↑)을 충족하지 못함. 강우 제거 후에도 약한 거리 구조는 있으나 사전 기준(-0.30) 미달. T2의 그래프 엣지는 관측 없이 정의 가능한 것(거리·배수구역·고도차)만 허용 → [docs/07](docs/07_rain_effect_results.md).
- T2 LOSO 진단(센서 1개 제외): 사전 기준(이웃 사용 모델이 강우+시간대 대비 이벤트 MAE 10%↑ 센서 6개 이상) 충족 10/18 → "T2 공간 신호 있음"(이벤트 부트스트랩 95% 구간 8~13개, P(≥6)=100%). 단 기준선이 약하고, 학습 모델 (4)(5)가 단순 IDW보다 낫다는 근거는 없다(전체 이벤트에서는 IDW가 1.0~1.3 mm 낮고 95% CI가 0을 포함하지 않지만, 큰 사건 2개를 제외하면 구분 불가) → [docs/08](docs/08_t2_loso_diagnosis.md). **범위: 이 T2 검증은 타깃의 기저선·규모를 알고 있다는 가정 하의 상대 상승폭 추정이며, 절대수위 추정이 아니다.** 발표용 메인 그림은 `outputs/figures/fig9_t2_loso_event_mae_ci.png`(fig8은 백업).
- 강수량: 서울시 강우량계 10분 자료(서울시 48개소 중 서울시 강남구 센서 18개에 배정해 사용, 2025-05~08) 정렬·검증 완료, 유의 강우 이벤트 10개(train 6 / val 2 / test 2). T1 시간 예측에 강우 특징을 더해 봤으나 사전 기준을 충족하지 못했다 → [docs/06](docs/06_rainfall_data.md).
- T2 GNN(2025): 센서 하나를 가리고 이웃의 현재 값·강우·시간대로 추정하는 GNN(가림-맞히기 학습, 도로거리 k=5 그래프)을 사전 고정 규칙으로 실행했다. 비 온 구간 오차 GNN 26.1 mm vs IDW 25.3 mm, 차이 +0.80 mm [−0.29, +2.08] → **구분 불가**, 그래프 구조 효과로 보고하지 않는다 → [docs/10](docs/10_t2_gnn_result.md).
- T2 재비교(2026): 같은 설정으로 평가 이벤트 13개(2025는 8개), 이웃 후보 48개 조건에서 다시 비교했다(판정 규칙은 실행 전 고정, [docs/11](docs/11_2026_recomparison_rules.md)). GNN 36.5 mm vs IDW 34.7 mm, 차이 +1.81 mm [−0.99, +4.72] → **구분 불가**. GNN은 강우+이웃 선형 모델보다 오차가 컸다(+2.50 mm [+0.87, +4.11]). 이웃 정보 자체는 도움이 됨(7/17, 기준 6). **두 해 모두 도로거리 그래프의 구조 효과를 확인하지 못했다** → [docs/13](docs/13_2026_recomparison_result.md).
- 그래프 보완(2026): 배수분구 소속은 받을 수 없어, 지형 고도(Copernicus 30 m)로 "높은 곳 → 낮은 곳" 방향 그래프(G1)와 랜덤 그래프(G2)를 사전 고정 규칙으로 비교했다. G1은 도로거리 GNN보다 나빴고(+1.03 mm [+0.52, +1.56]), **도로거리 그래프와 랜덤 그래프는 같았다**(−0.03 mm [−0.47, +0.49]). 지금 GNN은 어느 센서와 연결됐는지를 활용하지 못한다 → [docs/15](docs/15_graph_alternatives_result.md).
- 시공간 GNN 단기 예측(2026): 센서 있는 곳의 10분·30분 뒤 수위를 이웃 센서의 지난 1시간 흐름으로 예측했다(도로거리·상관 그래프 2종, 규칙 사전 고정). 30분 뒤 이벤트 MAE: 선형(강우+자기이력) 22.70 mm, G-road 22.18, G-corr 22.22. 차이 −0.53 mm [−1.80, +0.70] → **구분 불가**, 그래프 구조 효과로 보고하지 않는다 → [docs/19](docs/19_t1_st_gnn_result.md).
- 강우 강도별 과거 요약(2026): 사건 13개에서 총강우량과 센서 중앙 첨두 상승이 함께 움직였다(순위상관 0.90). 50 mm 이상 비 5건에서는 센서 중 13~22개가 '큰 상승' 이상이었으나 같은 강우라도 편차가 크다. 대시보드는 이를 과거 사례 요약으로만 보여준다(예측·경보 아님) → [docs/34](docs/34_rain_vs_rise.md).
- 센서별 강우 반응(2026): 센서마다 사건 13개의 총강우와 최대 상승의 순위상관을 사전 고정 규칙으로 정리했다. 기록 안정 센서 39개 중 23개가 '강우와 함께 움직임'(95% 구간 하한>0), 16개는 '확인 안 됨'(사건이 적어 구분 불가). 같은 센서도 사건 편차가 크다. 대시보드에서 센서별 과거 반응(예측 아님)으로 보여준다 → [docs/35](docs/35_rain_response.md).
- 경보형 평가(2026, 이후 60분 안 '큰 상승' 도달): 학습 모델(로지스틱)이 단순 기준(현재 상승폭, 추세 외삽)보다 나빴다 → **경보형으로도 예측이 된다고 말할 수 없다**. 침수예상도(shp) 겹치기: 센서 54개 중 25개가 침수심1 영역 안이고 침수심2 이상에는 센서가 없다. 영역 안/밖 센서의 강우 반응 차이는 구분 불가(+88 mm [−58, +317]). 지도 툴팁에 배경 정보로만 표시 → [docs/36](docs/36_alert_and_flood.md).
- 실제 침수 피해와 수위(2025, 탐색): 강남은 피해 기록이 1건뿐이라 피해가 몰린 은평·강서·서대문·도봉·강북 센서 53개의 2025-08 수위(OpenAPI로 과거 1분 자료)를 침수흔적도와 맞췄다. 그 날 최대 상승이 큰 센서 근처에서 피해가 났는지는 08-13만 약하게 확인(AUC 0.68 [0.52, 0.82])되고 08-22·23은 구분 불가. **정정:** 08-21~24는 비가 오지 않은 날이라 그 날의 피해 기록은 접수 시각일 가능성이 높아 선행·예측 분석은 폐기했고, 실제 침수일은 08-13 하루뿐이다 → [docs/37](docs/37_real_flood_t4.md).
- 사건 초반 정보로 센서별 최대 상승 예측(T5, 2026 학습 → 2025 검증): 사건 시작 2시간 뒤의 누적 강우·현재 상승폭으로 사건 최대 상승을 예측. 릿지 회귀가 점추정으로 일관되게 가장 낮은 오차(195.9 vs 기준 203.9~228.4 mm)였으나 구간이 0을 포함해 **사전 규칙상 예측이 된다고 보고하지 않는다**. 사후 추가 평가(방향 바꾸기, 두 해 합쳐 사건 하나 빼기 21개 사건, 센서별 강우량계)도 점추정은 모두 모델 쪽이지만 주 판정(두 해 합침)은 통과하지 못했다. 새 달(2026-09, 약한 비 사건 1개)에서는 모델이 오히려 크게 과대예측했다(MAE 271 vs 현재 최대 유지 98 mm) → [docs/38](docs/38_peak_prediction.md).
- 대시보드 표시 기준: 관로 크기를 몰라 위험도 대신 **평소 대비 상승 단계**(50/200/500 mm)로 확정. 단계는 센서가 있는 곳에만 칠하고, 센서 없는 곳 추정은 비교선으로만 보여준다(추정이 실제 '매우 큰 상승'을 맞힌 비율 8~19%) → [docs/16](docs/16_rise_levels.md). 뼈대: `streamlit run dashboard.py`.
- 센서 간 시차(2026): 비 사건마다 센서가 오르기 시작하는 시점을 비교하면 10~60분 시차가 반복된다(사전 고정 판정 L1·L2 모두 "신호 있음", 반복되는 쌍 141개). 다만 대부분 센서별 반응 속도 차이로 설명되고, 지형 고도로는 설명되지 않았다(E1·E2 구분 불가) → [docs/21](docs/21_lead_lag_result.md), [docs/23](docs/23_lead_elev_result.md).
- 시공간 GNN 단기 예측(2026, 센서 있는 곳): 30분 뒤 GNN 22.2 mm vs 강우+자기이력 선형 22.7 mm, 차이 −0.51 mm [−1.81, +0.74] → **구분 불가**([docs/19](docs/19_t1_st_gnn_result.md)). 연결을 학습하는 GNN도 구분 불가([docs/29](docs/29_t1_adapt_result.md)). **입력 120분·60분 뒤에서는 GNN이 선형을 넘었다**(−1.58 mm [−3.13, −0.30], 약 5%) → [docs/28](docs/28_t1_long_result.md). 이긴 곳은 물이 빠지는 구간이고(사후 참고), 차오르는 구간은 모든 모델이 "직전 값 그대로"보다 낫지 않다. 이웃 연결을 끊은 GNN도 선형을 넘었고(−1.35 [−2.97, −0.12]) 이웃 있는 GNN과 구분되지 않아, **우위는 그래프가 아니라 시간 모델 효과**다. 시드를 바꿔도 재현됐다 → [docs/31](docs/31_t1_nbr_result.md).
- 미래 강우 상한 실험: 실제로 내린 30분 강우를 선형 모델에 더하면 30분 뒤 오차 22.7 → 18.6 mm(−4.07 [−5.76, −2.06]), 큰 상승 첫 도달 1/94 → 25/94건. 그래프 효과(0.2~0.5 mm)의 약 8배다. **30분 앞 경보에는 강우 예보가 핵심**이다(실시간에 쓸 수 없는 상한) → [docs/33](docs/33_t1_oracle_result.md).
- 큰 상승 미리 잡기: 30분 전에 200 mm 이상 상승이 처음 오는 순간을 잡은 모델이 사실상 없다(94건 중 0~1건). 10분 전이면 선형이 약 3분의 1을 잡는다(참고). **예상선을 경보로 쓰면 안 된다** → [docs/25](docs/25_t1_warning_result.md).
- 공개 강우량계 실시간 예보(2026-11-30): 서울시 강우량계 48곳의 최근 30분 비로 앞으로 30분 비를 예측해 넣으면 30분 전 큰 상승 감지가 1/94 → 13/94건(헛경보 그대로, 사전 판정 U2 통과). 실제 미래 강우 상한(25/94) 이득의 절반을 공개 데이터만으로 되찾았다. 평균 오차는 구분 불가 → [docs/40](docs/40_t1_public_rain_result.md). **2025년에서도 재현**: 5/93 → 35/93건(상한 49/93, 사전 판정 Y2 통과) → [docs/44](docs/44_t1_public_rain_2025_result.md).
- 비선형 모델(그래디언트 부스팅, 2026-11-30): 같은 입력으로 선형을 부스팅으로 바꾸면 30분 뒤 오차가 오히려 커졌다(+2.47 mm, 사전 판정 V1 나빠짐, 큰 상승 감지 V2 구분 불가). 지금 자료 규모에서는 모델보다 입력 정보(앞으로 내릴 비)가 성능을 바꾼다 → [docs/42](docs/42_t1_nonlinear_result.md).
- 강우 예보에 2025 강우 추가 학습(2026-11-30): 30분 뒤 평균 오차 22.04 → 21.21 mm(사전 판정 P2 통과, 기존 모델 대비 −1.50 mm)지만 큰 상승 감지는 13/94 그대로(P1 구분 불가). 큰 비를 낮게 잡는 한계는 남았다 → [docs/46](docs/46_t1_rain_pool_result.md).
- **아직 없는 것:** 침수·위험 라벨(수위만 있음), 관로 제원·실제 관로 연결.
- 그래프는 도로망 근접 기반 연구용 근사이며 실제 하수관로 연결·흐름 방향이 아니다.
- 상세 평가와 로드맵은 [docs/](docs/) 참고 (아래 13절).

## 3. 김승진 담당 업무

- 하수관로 원본 데이터 다운로드 및 관리
- 지점명 텍스트 정제
- 자치구 코드 기반 1차 검증
- Kakao Local API를 이용한 지점 좌표 확보
- 좌표 획득 실패 지점 시설명 재검색 (좌표를 임의로 만들지 않고, 끝내 못 찾으면 제외)
- Streamlit + Folium 기반 대시보드, 위험도 판정 및 시각화
- 실제 수위 / 예측 수위 비교 화면, 경고 UI

## 4. 데이터 출처

서울 열린데이터광장 — "서울시 하수관로 수위 현황"

## 5. 원본 데이터 파일

전체 목록·크기·인코딩은 [data/README.md](data/README.md), 경로 상수는 `src/data/raw_paths.py` 한 곳에서 관리한다.

| 경로 | 내용 |
|---|---|
| `data/raw/sewer/2025/tv_swm_wal_mea_2025{06,07,08}.csv` | 수위 2025-06~08 (2025 분석의 입력) |
| `data/raw/sewer/2026/DrainpipeMonitoringInfo_2026{06..09}.csv` | 수위 2026-06~09 현행화본 (2026 재비교의 입력, 원본 zip은 `sewer/2026/zip/`) |
| `data/raw/sewer/2026/하수관로_수위_현황_202609.csv` | 수위 2026-09 구판 (Week 1 지점 테이블의 출처, 8~10절) |
| `data/raw/rain/2025/`, `data/raw/rain/2026/` | 서울시 강우량계 10분 자료 (2025-05~08, 2026-05~08) |

- 수위 원본은 월별 1~2 GB → **GitHub에 올리지 않는다** (`.gitignore` 처리, GitHub 100MB 제한 초과).
  팀원은 열린데이터광장(OA-2527 수위, OA-1168 강우)에서 같은 파일을 받아 위 경로에 넣는다.
- 원본은 절대 수정하지 않는다. 가공 결과는 `data/processed/`에만 저장한다.

## 6. 폴더 구조

```
seoul-flood-gnn/
├── data/
│   ├── raw/                  # 원본 (git 제외): sewer/ (수위 2025·2026·스냅샷), rain/ (강우 2025·2026, gauges/). 안내는 data/README.md
│   └── processed/            # 가공 결과: 지점 테이블, 매칭·품질 리포트, 강남 좌표·도로망·그래프·시계열·데이터셋·기준 모델·T2 진단 결과
├── src/
│   ├── data/                 # 정제, 위치 매칭, 지오코딩, 도로망, 그래프, 시계열, 강우 정렬, 예측 데이터셋
│   ├── models/               # baselines.py, rain_baselines.py (T1 시간 예측 기준 모델)
│   ├── analysis/             # 공간 신호·T2 LOSO 진단, T2 GNN(t2_gnn.py), 부트스트랩·민감도, 2026 재비교(t2_2026*.py), 발표용 그림
│   └── visualization/        # make_figures.py
├── tests/                    # 모듈별 셀프 테스트 (test_*.py)
├── outputs/figures/          # 분석 그림 PNG (+ slide/ : 발표 슬라이드용 그림)
├── docs/
│   ├── 01~13_*.md            # 분석·설계·결과·계획 문서(번호는 코드 주석에서 참조하므로 바꾸지 않는다)
│   ├── presentation/         # 중간발표 자료(슬라이드 + 대본) md
│   ├── assets/               # 문서·발표에 쓰는 외부 이미지 (출처를 확인해 사용)
│   └── logs/                 # 주차별 실습일지 HWP (git 제외)
├── notebooks/
├── .env.example  .gitignore  requirements.txt  main.py
```

## 7. 실행 방법 (Windows, VS Code 터미널, Python 3.10+)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.data.inspect_water_level   # 원본 구조 검사 (약 2~3분)
python main.py                           # 지점 테이블 + 품질 리포트 생성 (약 30초)
python -m tests.test_clean_nodes         # 정제/검증 로직 셀프 테스트
```

지오코딩은 `.env.example`을 `.env`로 복사한 뒤 `KAKAO_REST_API_KEY`를 채워야 한다 (`.env`는 git에 올리지 않는다).

> 8~10절은 Week 1 기준(2026-09 원본, 전 구 690개 지점)이다. 강남 분석(2025-06~08)은 12절 참고.

콘솔에 한글이 깨지면 `$env:PYTHONIOENCODING="utf-8"` 후 실행.

## 8. 데이터 처리 흐름

```
raw CSV (cp949, 22.5M행)
  → 100만 행 단위 청크 읽기 (메모리 절약, 모든 값 문자열로 읽어 '06' 같은 앞자리 0 보존)
  → (고유번호, 구분코드, 구분명) 조합별 측정 건수 / 최초·최종 측정시각 집계
  → 텍스트 정제 (공백·줄바꿈·제어문자만 정리, 의미 변경 없음)
  → 자치구 1차 검증 → 검토 사유(review_reason) 기록
  → sewer_nodes_cleaned.csv (utf-8-sig, Excel에서 바로 열림) + data_quality_report.txt
```

## 9. 현재 확인된 데이터 구조 (202609)

| 컬럼 | 내용 | 결측 | 고유값 |
|---|---|---|---|
| 고유번호 | 지점 ID, 형식 `구분코드-일련번호` (예: `06-0002`) | 0 | **690** |
| 구분코드 | `01`~`25` 자치구 코드 | 0 | 25 |
| 구분명 | 자치구 약칭 (`동대문`, `중` = 중구, "구" 미포함) | 0 | 25 |
| 측정일자 | `2026-09-01 00:00:00.0` 형식, 2026-09-01 ~ 09-30 | 0 | 2,493,119 |
| 측정수위 | 숫자 | 0 | 265 |
| 통신상태 | `통신양호` 한 값만 존재 | 0 | 1 |

- 인코딩: **cp949**. 헤더 첫 글자가 BOM 대신 `?`로 저장되어 있어(`?고유번호`) 코드에서 제거한다.
- 완전 중복 행 0개.
- 측정 지점은 **690개**다. 기획서의 346개와 다르다 → 팀에서 확인 필요.
- 구분코드 ↔ 구분명은 1:1로 일치하고, 고유번호 접두부 = 구분코드가 690개 모두에서 성립한다.
- 지점마다 측정 주기가 다르다 (추정 주기 약 1분: 540개, 약 1시간: 98개, 약 2시간: 43개, 기타: 9개).
- 측정 기간이 짧은 지점 19개 (예: 21-0052~0055는 9/11에 1건만 존재) → `needs_review=True`.

`sewer_nodes_cleaned.csv` 컬럼:
`node_id, raw_node_id, district_code, district_name, n_records, first_measured, last_measured, coverage_pct, approx_interval_min, needs_review, review_reason`

## 10. 아직 확인되지 않은 사항

- **지점명 컬럼이 원본에 없다.** 그래서 `raw_point_name` / `cleaned_point_name`은 만들지 않았다. Week 2 Kakao 검색에 쓸 지점 위치 정보는 별도 데이터로 확보해야 한다.
- **좌표(위도/경도)가 원본에 없다.** 그래서 `latitude` / `longitude`는 만들지 않았다.
- 측정수위 단위 (m로 추정, 확인 필요)
- 구분코드 공식 정의: 01 종로 ~ 25 강동 관례 순서와 일치하지만 공식 코드 정의서와 대조하지 않음 (확인 필요)
- 고유번호 형식의 공식 정의 (확인 필요)
- 통신 불량일 때 행이 빠지는지, 다른 값으로 기록되는지 (확인 필요)
- 기획서 346개와 실제 690개의 차이 원인 (확인 필요)

## 11. 다음 단계

우선순위순 (완료된 단계의 근거는 2절과 [docs/](docs/), 판정 기준은 [docs/11](docs/11_2026_recomparison_rules.md), 주간 체크리스트는 [docs/12](docs/12_week10_plan.md)):

1. 2차 중간발표 자료(1차 이후 진행: 시차 분석, 시공간 GNN 판정, 큰 상승 감지, 60분 뒤 결과)
2. 대시보드 다듬기(팀원 담당): 센서 없는 곳 비교선은 IDW를 기본으로([docs/15](docs/15_graph_alternatives_result.md)), 30분 뒤 예상선은 M2 선형([docs/19](docs/19_t1_st_gnn_result.md)), 예상선은 경보가 아니라는 안내([docs/25](docs/25_t1_warning_result.md)), 표시 원칙은 [docs/16](docs/16_rise_levels.md)
3. 실제 강우 예보(초단기 강수 예측·레이더)로 상한 실험 다시 확인([docs/33](docs/33_t1_oracle_result.md))
4. 최종 발표: 근사 그래프로는 구조 효과 없음, GNN 우위(60분 뒤)는 시간 모델 효과, 실제 관로 정보와 강우 예보가 필요한 이유
5. 실제 관로 연결·배수구역 자료를 얻으면 같은 사전 고정 방식([docs/14](docs/14_graph_alternatives_rules.md))으로 다시 비교

## 12. 강남구 분석 파이프라인 재현 순서 (2025-06~08)

원본 `data/raw/sewer/2025/tv_swm_wal_mea_2025{06,07,08}.csv`가 필요하다(git 제외, 열린데이터광장에서 직접 다운로드).

```powershell
python -m src.data.analyze_location_match       # 시계열 고유번호 ↔ 위치정보 매칭 검증 (data/raw/sewer/snapshot/서울시 하수관로 수위 현황.csv 필요)
python -m src.data.analyze_gangnam_quality      # 강남 2025-08 노드 품질, 6~8월 비교
python -m src.data.analyze_district_quality      # 자치구별 안정 노드 비교 → 강남 선정 근거
python -m src.data.prepare_geocoding_input       # 강남 HIGH 20개 지오코딩 입력
python -m src.data.geocoder                      # Kakao 지오코딩 (.env에 KAKAO_REST_API_KEY 필요)
python -m src.data.geocode_retry                 # 실패 지점 시설명 재검색
python -m src.data.validate_coordinates          # 좌표 검증 + 지도
python -m src.data.build_road_network            # OSMnx 도로망 (Overpass 호출)
python -m src.data.build_station_graph           # 도로거리 k-NN / 반경 그래프
python -m src.data.prepare_station_timeseries    # 18개 노드 1분 수위 행렬 + 마스크 (약 3분)
python -m src.data.build_forecast_dataset        # 10/30분 예측 샘플·시간순 분할·정규화 통계
python -m src.models.baselines                   # 기준 모델(마지막 관측값, 노드별 Ridge) 평가
python -m src.data.prepare_rainfall             # 강우량 10분 격자·품질·이벤트·수위 반응 (data/raw/rain/2025/서울시_강우량_정보_2025년{05..08}월.csv 필요)
python -m src.data.assign_rain_gauges          # 센서별 최근접 강우량계 배정 (data/raw/rain/gauges/서울시 강우량계 위치정보.xlsx 필요)
python -m src.models.rain_baselines             # 강우 입력 효과(노드별 Ridge + 강우 특징) 비교
python -m src.analysis.spatial_signal           # 공간 신호 진단 (GNN 학습 전, test 미사용) + fig5/fig6
python -m src.analysis.spatial_signal_rain_adjusted  # 강우 제거 후 공간 진단 + fig7
python -m src.analysis.spatial_signal_profile_adjusted  # 일주기 제거 후 재진단(10분·1시간) + 3-NN 일치율 순열검정
python -m src.analysis.t2_loso                  # T2 LOSO 진단(센서 1개 제외, 타깃 과거값 미사용) + fig8
python -m src.analysis.t2_loso_bootstrap       # 이벤트 부트스트랩 95% CI + fig9 (t2_loso 의 예측 npz 필요, git 제외)
python -m src.analysis.t2_harm_sensors         # 이웃이 해가 된 센서 4개 정리
python -m src.analysis.t2_loso_sensitivity     # 민감도(사후): 23-0014 제외, 큰 사건 5·8 제외
python -m src.analysis.t2_case_figure          # 사례 그림 fig10: 23-0014와 23-0021
python -m src.analysis.rain_events_figure      # 이벤트 분포 그림 fig11 (일강우, train/val/test 구간, 유의 이벤트 10개)
python -m src.analysis.t2_gnn                  # T2 GNN (18 타깃 x 5폴드 x 3시드, 예측 npz는 git 제외)
python -m src.analysis.t2_gnn_eval             # 사전 고정 판정(GNN − IDW, GNN − (4)) → docs/10
python -m src.analysis.t2_gnn_peaks            # 첨두 지표(사후 서술용)
python -m src.analysis.t2_gnn_sensitivity      # 사후 민감도 8개 설정(판정에 쓰지 않음)
python -m src.visualization.make_figures         # outputs/figures PNG + index.html
```

- 그래프 간선은 도로망 근접 기반 연구용 근사이며 실제 하수관로 연결이 아니다.
- 용량 때문에 git에 올리지 않은 재생성 가능 파일(`.gitignore` 참고):
  `gangnam_station_timeseries.csv`, `gangnam_station_observation_mask.csv`(같은 내용이 커밋된 `gangnam_station_timeseries.npz`에 있음),
  `gangnam_forecast_samples_h{10,30}.csv`.
- **원본 CSV 없이 이어서 작업하는 방법:** clone 후 `pip install -r requirements.txt` → `python -m src.data.build_forecast_dataset`(npz에서 샘플 CSV 재생성, CSV가 없으면 npz만으로 검증) → `python -m src.models.baselines`.
  결과는 커밋된 기준 모델 지표와 1e-15 수준까지 일치함을 확인했다(2026-10-17, Python 3.13, numpy 2.5, pandas 3.0).
  원본(`data/raw`)은 시계열을 처음부터 다시 만들거나 강수량 정렬 등 새 분석을 할 때만 필요하다.
- `gangnam_road_network.graphml`, `gangnam2026_road_network.graphml`은 OSM 데이터가 시간에 따라 바뀌므로 재현성을 위해 커밋한다.
- 테스트: `python -m tests.<테스트파일명>` (예: `python -m tests.test_baselines`)

## 12-1. 2026 재비교 파이프라인 (2026-06~08)

원본 `data/raw/sewer/2026/DrainpipeMonitoringInfo_2026{06,07,08}.csv`, `data/raw/rain/2026/rain_2026{05..08}.csv`가 필요하다. 규칙은 [docs/11](docs/11_2026_recomparison_rules.md).

```powershell
python -m src.data.prepare_station_timeseries_2026   # 강남 116개 1분 시계열, 품질 규칙 R1·R2, 센서 선정 (약 1.5분)
python -m src.data.build_station_graph_2026          # pool 좌표(2025 재사용 + Kakao), 도로망·도로거리, k=5 이웃 관측률
python -m src.data.prepare_rainfall_2026             # 강우 격자, 이벤트(평가 13개), 센서별 최근접 강우량계
python -m src.analysis.t2_2026 --part loso           # 기준 모델 (1)~(5) (약 1분)
python -m src.analysis.t2_2026 --part gnn            # GNN 17 타깃 x 5폴드 x 3시드 (약 1시간)
python -m src.analysis.t2_2026 --part h              # 신규 센서 H 3개 분리 검증(참고)
python -m src.analysis.t2_2026_eval                  # 사전 고정 판정 P1~P3, S1
python -m src.analysis.figures_2026                  # 센서 지도, 모델별 오차 그림 (그래프 보완 판정 그림 포함)

# 그래프 보완 실험 (docs/14, docs/15)
python -m src.data.sensor_elevation_2026             # 센서 고도 (Copernicus GLO-30 타일을 data/raw/dem/ 에 내려받음)
python -m src.analysis.t2_graph --part diag          # 실행 전 진단
python -m src.analysis.t2_graph --part elev          # G1 고도 방향 GNN (약 55분)
python -m src.analysis.t2_graph --part rand          # G2 랜덤 대조군 GNN (약 55분)
python -m src.analysis.t2_graph_eval                 # 사전 고정 판정 Q1~Q3

# 상승 단계와 대시보드 (docs/16, docs/34)
python -m src.analysis.rise_levels                   # 단계 근거 보고서

# 센서 간 시차·고도 (docs/20~23)
python -m src.analysis.lead_lag                      # 시차 판정 L1·L2
python -m src.analysis.lead_elev                     # 고도 판정 E1·E2

# 시공간 GNN 단기 예측 (docs/17·19, 24~29)
python -m src.analysis.t1_st                         # 입력 60분, 10·30분 뒤 (약 1시간, 혼자 돌릴 때)
python -m src.analysis.t1_st_eval                    # 판정 F1~F5
python -m src.analysis.t1_warning                    # 큰 상승 30분 전 감지 W1·W2 (t1_st 예측 필요)
python -m src.analysis.t1_long                       # 입력 120분, 30·60분 뒤 (수 시간)
python -m src.analysis.t1_long_eval                  # 판정 D1·D2
python -m src.analysis.t1_adapt                      # 연결 학습 GNN
python -m src.analysis.t1_adapt_eval                 # 판정 A1·A2 (t1_st 예측 필요)
python -m src.analysis.t1_nbr                       # 이웃 없는 GNN + G-road 시드 3·4·5 (약 1시간 45분)
python -m src.analysis.t1_nbr_eval                  # 판정 N1·N2·R1 (t1_long 예측 필요)
python -m src.analysis.t1_oracle                    # 미래 강우 상한 (10초)
python -m src.analysis.t1_oracle_eval               # 판정 O1·O2
python -m src.analysis.t1_public_rain               # 공개 강우량계 실시간 강우 예보 (30초, docs/39·40)
python -m src.analysis.t1_public_rain_eval          # 판정 U1·U2
python -m src.analysis.t1_public_rain_2025          # 같은 방법, 2025 자료 재현 검증 (docs/43·44)
python -m src.analysis.t1_public_rain_2025_eval     # 판정 Y1·Y2
python -m src.analysis.t1_nonlinear                 # 비선형 모델(그래디언트 부스팅) + 공개 예보 (약 10분, docs/41·42)
python -m src.analysis.t1_nonlinear_eval            # 판정 V1·V2
python -m src.analysis.t1_rain_pool                 # 강우 예보 학습에 2025 강우 추가 (docs/45·46)
python -m src.analysis.t1_rain_pool_eval            # 판정 P1·P2
python -m src.analysis.t1_error_breakdown [--long]   # 변화 크기별 오차 (사후 참고)

# 강우 반응·경보형·침수 자료·사건 초반 예측 (docs/34~38)
python -m src.analysis.rain_vs_rise                  # 강우 강도별 과거 상승 단계 요약
python -m src.analysis.rain_response                 # 센서별 강우-상승 반응 (docs/35)
python -m src.analysis.t3_alert                      # 경보형 평가 (규칙 t3_alert_rules.py, docs/36)
python -m src.analysis.flood_overlay                 # 침수예상도 겹치기 (data/raw/flood/침수예상도/ 필요, docs/36)
python -m src.data.fetch_sewer_api                   # 2025-08 피해 구 5곳 수위(OpenAPI, SEOUL_OPENAPI_KEY 필요)
python -m src.data.geocode_sewer_api                 # 센서 주소 → 좌표 (KAKAO_REST_API_KEY, 지도/로컬 사용 설정 필요)
python -m src.analysis.t5_peak                       # 사건 초반 정보로 센서별 최대 상승 예측 (docs/38)
python -m src.analysis.t4_flood                      # 실제 침수 피해와 수위 (규칙 t4_flood_rules.py, 침수흔적도 2025 필요, docs/37)
streamlit run dashboard.py                           # 대시보드: 지금(실시간, .env 의 SEOUL_OPENAPI_KEY 필요) / 재생(2026-06~08)
```

- 실행은 하나씩 돌린다. 여러 개를 동시에 돌리면 CPU 스레드가 겹쳐 각각 2배 이상 느려진다.

- 콘솔 출력에 한글이 깨지거나 인코딩 오류가 나면 `$env:PYTHONUTF8="1"` 후 실행한다.

## 13. 문서 (docs/)

md 문서는 `docs/`에서 관리한다.

| 파일 | 내용 |
|---|---|
| [01_progress_and_roadmap.md](docs/01_progress_and_roadmap.md) | 진행상황 평가, 문제 진단, 로드맵, 판정 기준 |
| [02_dataset_design.md](docs/02_dataset_design.md) | 데이터셋 설계 고려사항, 분할·평가 설계, 체크리스트 |
| [03_midterm_with_dataset.md](docs/03_midterm_with_dataset.md) | 중간발표 안 A (데이터셋 포함) |
| [04_midterm_without_dataset.md](docs/04_midterm_without_dataset.md) | 중간발표 안 B (데이터셋 제외) |
| [05_spatial_signal_result.md](docs/05_spatial_signal_result.md) | 공간 신호 진단 결과 (Phase A) |
| [06_rainfall_data.md](docs/06_rainfall_data.md) | 강수량 데이터 명세, 품질, 이벤트, 수위 반응 시차, 입력 규칙 (Phase B) |
| [07_rain_effect_results.md](docs/07_rain_effect_results.md) | 강우 효과: T1 Ridge+강우 비교(사전 규칙상 실패), 강우 제거 후 공간 진단 |
| [08_t2_loso_diagnosis.md](docs/08_t2_loso_diagnosis.md) | 일주기 제거 재진단, T2 LOSO 진단(사전 기준 충족 10/18, 단 IDW와 동급) |
| [09_midterm_qa.md](docs/09_midterm_qa.md) | 중간발표 예상 질문과 답변 요지 (중간발표 시점 기준) |
| [10_t2_gnn_result.md](docs/10_t2_gnn_result.md) | T2 GNN 결과(2025): 사전 고정 판정 구분 불가, 첨두 지표·사후 민감도(참고) |
| [11_2026_recomparison_rules.md](docs/11_2026_recomparison_rules.md) | 2026 우기 재비교 사전 고정 규칙(P1~P3, S1, 센서 역할, H, J1·J2) |
| [12_week10_plan.md](docs/12_week10_plan.md) | 10주차 계획(결과 정리, 관로 근사 정보 문의, 위험도 정의, 대시보드 뼈대), 관로 정보 미확보 시 대체 설계 |
| [13_2026_recomparison_result.md](docs/13_2026_recomparison_result.md) | 2026 우기 재비교 결과: P1 구분 불가, P2 선형보다 나쁨, P3 구분 불가, S1 공간 신호 있음 |
| [14_graph_alternatives_rules.md](docs/14_graph_alternatives_rules.md) | 그래프 보완 실험 사전 고정 규칙(G1 고도 방향, G2 랜덤 대조군, 판정 Q1~Q3)과 실행 전 진단 |
| [15_graph_alternatives_result.md](docs/15_graph_alternatives_result.md) | 그래프 보완 결과: G1 도로거리보다 나쁨, 도로거리 = 랜덤(구조 기여 확인 안 됨) |
| [16_rise_levels.md](docs/16_rise_levels.md) | 대시보드 표시 기준: 평소 대비 상승 단계(50/200/500 mm), 센서 없는 곳 표시 원칙 |
| [17_t1_st_gnn_rules.md](docs/17_t1_st_gnn_rules.md) | 시공간 GNN 단기 예측(센서 있는 곳 10·30분 뒤) 사전 고정 규칙(F1~F5) |
| [18_week11_status.md](docs/18_week11_status.md) | 11주차 진행 상황과 다음 할 일(이어서 작업할 때 먼저 읽기) |
| [19_t1_st_gnn_result.md](docs/19_t1_st_gnn_result.md) | 시공간 GNN 단기 예측 결과: F1~F5 구분 불가, 변화 크기별 오차(사후 참고) |
| [20_lead_lag_rules.md](docs/20_lead_lag_rules.md) | 센서 간 시차 사전 고정 규칙(L1·L2) |
| [21_lead_lag_result.md](docs/21_lead_lag_result.md) | 센서 간 시차 결과: 신호 있음(반복 쌍 141개), 대부분 센서별 반응 속도 차이 |
| [22_lead_elev_rules.md](docs/22_lead_elev_rules.md) | 반응 속도와 지형 고도 사전 고정 규칙(E1·E2) |
| [23_lead_elev_result.md](docs/23_lead_elev_result.md) | 고도 결과: E1·E2 구분 불가(고도로 설명 안 됨) |
| [24_t1_warning_rules.md](docs/24_t1_warning_rules.md) | 큰 상승 30분 전 감지 사전 고정 규칙(W1·W2) |
| [25_t1_warning_result.md](docs/25_t1_warning_result.md) | 큰 상승 감지 결과: 모든 모델 거의 못 잡음, 10분 전은 선형이 약 3분의 1(참고) |
| [26_t1_long_rules.md](docs/26_t1_long_rules.md) | 입력 120분·60분 뒤 확장 사전 고정 규칙(D1·D2) |
| [27_t1_adapt_rules.md](docs/27_t1_adapt_rules.md) | 연결 학습 GNN(G-adapt) 사전 고정 규칙(A1·A2) |
| [28_t1_long_result.md](docs/28_t1_long_result.md) | 60분 뒤 결과: D1·D2 GNN이 선형을 넘음(약 5%), 이긴 곳은 물 빠지는 구간(참고) |
| [29_t1_adapt_result.md](docs/29_t1_adapt_result.md) | 연결 학습 GNN 결과: A1·A2 구분 불가, 학습된 연결이 균등 평균으로 수렴 |
| [30_t1_nbr_rules.md](docs/30_t1_nbr_rules.md) | 60분 뒤 우위의 이웃 기여·시드 재현 사전 고정 규칙(N1·N2·R1) |
| [31_t1_nbr_result.md](docs/31_t1_nbr_result.md) | 이웃 없는 GNN 결과: N1 구분 불가, N2 넘음, R1 재현됨 → 우위는 시간 모델 효과 |
| [32_t1_oracle_rules.md](docs/32_t1_oracle_rules.md) | 미래 강우 상한 실험 사전 고정 규칙(O1·O2) |
| [33_t1_oracle_result.md](docs/33_t1_oracle_result.md) | 미래 강우 상한 결과: 오차 18% 감소, 큰 상승 1/94 → 25/94(둘 다 충족) |
| [34_rain_vs_rise.md](docs/34_rain_vs_rise.md) | 강우 강도별 과거 상승 단계 요약(총강우량과 센서 상승 ρ=0.90, 편차 큼)과 대시보드 개편(재생 모드) |
| [35_rain_response.md](docs/35_rain_response.md) | 센서별 강우-상승 반응(39개 중 23개 강우와 함께 움직임, 16개 확인 안 됨, 예측 아님) |
| [36_alert_and_flood.md](docs/36_alert_and_flood.md) | 경보형 평가(학습 모델이 단순 기준보다 나쁨)와 침수예상도 겹치기(안/밖 센서 반응 구분 불가) |
| [37_real_flood_t4.md](docs/37_real_flood_t4.md) | 실제 침수 피해(침수흔적도 2025)와 수위(탐색, 08-21~24 분석은 비가 없는 날이라 폐기 정정) |
| [38_peak_prediction.md](docs/38_peak_prediction.md) | 사건 초반 정보로 센서별 최대 상승 예측(T5): 점추정은 일관되게 낫지만 사전 규칙 기준은 미충족 |
| [39_t1_public_rain_rules.md](docs/39_t1_public_rain_rules.md) | 공개 강우량계 실시간 강우 예보 사전 고정 규칙(U1·U2) |
| [40_t1_public_rain_result.md](docs/40_t1_public_rain_result.md) | 공개 강우량계 예보 결과: 큰 상승 1/94 → 13/94(U2 통과), 평균 오차 구분 불가 |
| [41_t1_nonlinear_rules.md](docs/41_t1_nonlinear_rules.md) | 비선형 모델(그래디언트 부스팅) + 공개 예보 사전 고정 규칙(V1·V2) |
| [42_t1_nonlinear_result.md](docs/42_t1_nonlinear_result.md) | 비선형 모델 결과: V1 나빠짐, V2 구분 불가(모델보다 입력 정보가 중요) |
| [43_t1_public_rain_2025_rules.md](docs/43_t1_public_rain_2025_rules.md) | 공개 강우량계 예보 2025 재현 검증 사전 고정 규칙(Y1·Y2) |
| [44_t1_public_rain_2025_result.md](docs/44_t1_public_rain_2025_result.md) | 2025 재현 결과: 큰 상승 5/93 → 35/93(Y2 재현), 평균 오차 구분 불가 |
| [45_t1_rain_pool_rules.md](docs/45_t1_rain_pool_rules.md) | 강우 예보에 2025 강우 추가 사전 고정 규칙(P1·P2) |
| [46_t1_rain_pool_result.md](docs/46_t1_rain_pool_result.md) | 결과: 평균 오차 −0.84 mm(P2 통과), 큰 상승 감지 구분 불가(P1) |
| [47_final_summary.md](docs/47_final_summary.md) | 최종발표 준비: 지금까지 한 것과 한계, 후속 과제, 발표 때 같이 말할 것 |
| [presentation/final/](docs/presentation/final/README.md) | 최종발표 슬라이드 원본, 기말보고서 생성 스크립트, 미리보기 스크립트 (다른 컴퓨터에서 이어서 작업할 때 여기부터) |
| [figures/README.md](docs/figures/README.md) | 발표·실습일지에 쓴 그림을 용도별로 모은 목록 |
| [presentation/midterm_presentation.md](docs/presentation/midterm_presentation.md) | 중간발표 슬라이드 18장 + 백업 6장, 슬라이드별 발표 대본 |
