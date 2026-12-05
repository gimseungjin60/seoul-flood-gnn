"""최종발표 슬라이드 미리보기: 슬라이드마다 PNG로 캡처하고 4장씩 모은 시트를 만든다.

실행 (저장소 루트에서):
    python docs/presentation/final/preview/build.py            # 전체
    python docs/presentation/final/preview/build.py toc public # 일부 슬라이드 id만
결과: docs/presentation/final/preview/out/ (git 제외)
필요: Chrome(또는 Edge), Pillow. 네트워크는 끄고 애니메이션은 끝난 상태로 찍는다.
글꼴: Noto Sans KR 이 설치돼 있어야 실제와 비슷하게 보인다 (Space Grotesk 는 없으면 Arial 로 대체).
"""
import glob
import json
import os
import shutil
import subprocess
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, '..', 'deck', 'project')
OUT = os.path.join(HERE, 'out')
only = sys.argv[1:]

CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which('google-chrome') or '', shutil.which('chromium') or '',
]
chrome = next((c for c in CANDIDATES if c and os.path.exists(c)), None)
if not chrome:
    sys.exit('Chrome/Edge 를 찾지 못했다. CANDIDATES 에 경로를 추가할 것.')

os.makedirs(OUT, exist_ok=True)
deck = json.load(open(os.path.join(DECK, 'deck.json'), encoding='utf-8'))
css = open(os.path.join(DECK, 'deck.css'), encoding='utf-8').read()
base = """* { margin: 0 } body { font: 32px/1.2 sans-serif }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate }
section[hidden], aside, noscript { display: none !important }
h1 { font-size: 96px; font-weight: 600 } h2 { font-size: 64px; font-weight: 600 } h3 { font-size: 44px; font-weight: 600 }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
x-shape, x-icon, x-embed { display: block } x-shape { background: #888 }
* { animation: none !important }
"""
for i, sid in enumerate(deck['order']):
    if only and sid not in only:
        continue
    sec = open(os.path.join(DECK, 'slides', sid + '.html'), encoding='utf-8').read()
    html = ("<!doctype html><html><head><meta charset='utf-8'><style>" + base + "</style><style>" + css +
            "</style></head><body style='margin:0'>" + sec + "</body></html>")
    f = os.path.join(OUT, '%02d_%s.html' % (i + 1, sid))
    open(f, 'w', encoding='utf-8').write(html)
    png = os.path.join(OUT, '%02d_%s.png' % (i + 1, sid))
    subprocess.run([chrome, '--headless=new', '--disable-gpu', '--host-resolver-rules=MAP * ^NOTFOUND',
                    '--hide-scrollbars', '--window-size=1920,1080', '--screenshot=' + png,
                    'file:///' + os.path.abspath(f).replace(os.sep, '/')], capture_output=True, timeout=60)

for old in glob.glob(os.path.join(OUT, 'sheet*.png')):
    os.remove(old)
fs = sorted(glob.glob(os.path.join(OUT, '[0-9][0-9]_*.png')))
for k in range(0, len(fs), 4):
    im = Image.new('RGB', (1920, 1080), 'white')
    for j, fn in enumerate(fs[k:k + 4]):
        im.paste(Image.open(fn).convert('RGB').resize((960, 540)), ((j % 2) * 960, (j // 2) * 540))
    im.save(os.path.join(OUT, 'sheet%d.png' % (k // 4 + 1)))
print('slides:', len(fs), '->', OUT)
