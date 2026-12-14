# usage: image.py URL MODEL ; /v1/images/generations at 512 and 1024 px, 4 steps: first call and warm median seconds per image
import sys
from common import *
url, model = sys.argv[1], sys.argv[2]
RUNS = int(os.environ.get("RUNS", "4"))
for size in ("512x512", "1024x1024"):
    ts = []
    for i in range(RUNS):
        t0 = time.perf_counter()
        d = post(url, dict(model=model, prompt=f"a red fox sitting in a snowy forest, photo, take {i}", size=size, steps=4, seed=100 + i, response_format="b64_json"), 1800)
        if not d.get("data"):
            raise SystemExit(f"G.image {size}: no image in the answer: {str(d)[:200]}")
        ts.append(time.perf_counter() - t0)
    print(f"G.image {size}: first {ts[0]:.2f}s warm median {med(ts[1:]):.2f}s per image (n={len(ts) - 1})", flush=True)
