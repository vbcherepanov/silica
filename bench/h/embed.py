# usage: embed.py URL MODEL ; texts/s at batch 1/32/256 and 8 concurrent clients, short and ~512-token texts
import sys, random
from common import *
url, model = sys.argv[1], sys.argv[2]
W = open(os.path.join(os.path.dirname(__file__), "words.txt")).read().split()
def txt(n, s): r = random.Random(s); return " ".join(r.choice(W) for _ in range(n))
def run(batch, words, conc=1, reps=5):
    res = []
    for rep in range(reps + 1):
        t0 = time.perf_counter()
        def one(k): post(url, dict(model=model, input=[txt(words, rep * 1000 + k * 300 + j) for j in range(batch)]))
        with cf.ThreadPoolExecutor(conc) as ex: list(ex.map(one, range(conc)))
        if rep: res.append(batch * conc / (time.perf_counter() - t0))   # first run = warmup
    return res
for words, tag in [(8, "short"), (380, "512tok")]:
    for b in (1, 32, 256): report(f"B.embed {tag} batch={b} texts/s", run(b, words, 1, 5 if b < 256 else 3), "")
    report(f"B.embed {tag} 8 clients x batch1 texts/s", run(1, words, 8), "")
