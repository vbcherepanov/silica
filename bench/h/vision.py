# usage: vision.py URL MODEL ; 1 image at 448 and 1024 px, and 4 parallel; TTFT and tok/s (256 new tokens)
import sys, base64, io, subprocess, random
from common import *
url, model = sys.argv[1], sys.argv[2]
KW = json.loads(os.environ.get("EXTRAS", '{"chat_template_kwargs":{"enable_thinking":false}}'))
def img(px, seed):
    from PIL import Image, ImageDraw
    p = os.path.join(os.environ["BENCH_DATA"], f"img_{px}_{seed}.png")
    if not os.path.exists(p):
        r = random.Random(seed * 10007 + px); im = Image.new("RGB", (px, px), (r.randrange(256),) * 3); d = ImageDraw.Draw(im)
        for _ in range(60):
            x0, x1 = sorted((r.randrange(px), r.randrange(px))); y0, y1 = sorted((r.randrange(px), r.randrange(px)))
            d.rectangle([x0, y0, x1, y1], fill=tuple(r.randrange(256) for _ in range(3)))
        im.save(p)
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
def req(px, seed): return dict(model=model, max_tokens=256, temperature=0, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img(px, seed)}}, {"type": "text", "text": "Describe this image in detail."}]}], **KW)
for px in (448, 1024):
    t, r = [], []
    for i in range(6):
        ttft, tot, ct, _ = stream(url, req(px, i))   # distinct image per run: no image-cache hit
        if i: t.append(ttft); r.append((ct - 1) / (tot - ttft))
    report(f"F.vision {px}px ttft", t, "s"); report(f"F.vision {px}px decode tok/s", r)
for px in (448, 1024):
    w = []
    for rep in range(5):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(4) as ex: rs = list(ex.map(lambda k: stream(url, req(px, 100 + rep * 10 + k)), range(4)))
        w.append((med([x[0] for x in rs]), time.perf_counter() - t0))
    print(f"F.vision 4 parallel {px}px: ttft p50 {med([x[0] for x in w]):.2f}s wall {med([x[1] for x in w]):.2f}s", flush=True)
