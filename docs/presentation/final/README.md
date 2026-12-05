# 최종발표 자료와 기말보고서 (2026-12)

다른 컴퓨터에서 이어서 작업하기 위한 원본 모음이다. 발표 내용의 근거 수치는 [docs/47](../../47_final_summary.md)과 각 결과 문서(docs/10~46)에 있다.

## 들어 있는 것

| 경로 | 내용 |
|---|---|
| `deck/project/` | 최종발표 슬라이드 원본 (Claude Slides 아티팩트와 같은 구조: `deck.json`, `deck.css`, `slides/*.html`) |
| `assets/dashboard_replay.png` | 대시보드 재생 모드 캡처 (12주차). 보고서 그림 5와 발표 대시보드 장에 쓴다 |
| `report/make_report.py` | 기말보고서 docx 생성 스크립트 (python-docx) |
| `report/update_toc.ps1` | 보고서 목차 쪽 번호 채우기 (Windows + Word) |
| `preview/build.py` | 슬라이드를 Chrome으로 캡처해 넘침을 확인 (결과는 `preview/out/`, git 제외) |

## 발표 자료

- 원본 페이지: https://claude.ai/artifact/C62c8iMeoV8apWrdu1nYDJ (본인 계정에서만 열림, 공유는 페이지의 Share 메뉴)
  - 페이지에서 PPTX/PDF로 내려받을 수 있다.
  - **페이지에서 직접 고친 내용이 최신본이다.** 이 폴더는 2026-12-06 시점 사본이므로, 페이지에서 고친 뒤에는 이 폴더도 다시 맞춰 둔다.
- Claude로 이어서 고칠 때: 먼저 위 주소의 최신 파일을 읽게 한 뒤 고치게 한다. 페이지가 없어졌거나 새로 만들 때는 이 폴더를 `root`로 해서 다시 올리면 된다(`deck/project/...` 경로 그대로).
- 넘침 확인: `python docs/presentation/final/preview/build.py` (필요: Chrome 또는 Edge, Pillow, Noto Sans KR 글꼴)
- 말투 규칙: 1차 중간발표 덱과 같다. 발표 노트는 `[시간]` → "~요" 대본 → "강조:" → "다음 장 전환:" 순서다. 실험 장의 제목은 결과가 아니라 "한 일"로 쓰고, 결과는 숫자 카드와 아래 띠가 보여 준다.

## 기말보고서

```bash
pip install python-docx
python docs/presentation/final/report/make_report.py
# Windows + Word 가 있으면 목차 쪽 번호까지 채운다
powershell -ExecutionPolicy Bypass -File docs/presentation/final/report/update_toc.ps1
```

- 결과는 `docs/logs/기말보고서/`에 생긴다. 이 폴더는 git에서 제외되므로(실습일지·제출본은 올리지 않는다), **docx를 Word에서 직접 고친 내용은 git으로 옮겨지지 않는다.** 직접 고친 docx는 따로 옮기거나, 고친 문장을 `make_report.py`에 반영해 두면 어디서든 같은 파일을 다시 만들 수 있다.
- 그림 1~4는 `outputs/figures/slide/`(저장소에 있음), 그림 5는 `assets/dashboard_replay.png`를 쓴다.
- 노란 형광 `[작성 필요: …]` 칸은 아직 채우지 않은 부분이다 (교과목명, 지도교수, 제출일, 역할 확인, 기획서 목표, 1~6주차 날짜, 추가 성과, 팀 운영 반성, 소감 등).
- Mac에서는 `update_toc.ps1` 대신 Word에서 목차를 오른쪽 클릭 → 필드 업데이트 → 목차 전체 업데이트. 글꼴은 `make_report.py`의 `FONT`를 `AppleGothic`으로 바꿔도 된다.
- 문단·표·그림이 쪽 사이에서 갈리지 않도록 스크립트에 규칙이 들어 있다(표 행 나눔 금지, 제목은 다음 내용과 붙임, 큰 장은 새 쪽에서 시작).
