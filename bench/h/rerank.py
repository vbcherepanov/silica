# usage: rerank.py URL MODEL ; pairs/s at 16 and 64 docs
import sys, random
from common import *
url, model = sys.argv[1], sys.argv[2]
W = open(os.path.join(os.path.dirname(__file__), "words.txt")).read().split()
def txt(n, s): r = random.Random(s); return " ".join(r.choice(W) for _ in range(n))
for nd in (16, 64):
    xs = []
    for rep in range(6):
        t0 = time.perf_counter()
        post(url, dict(model=model, query=txt(12, 1), documents=[txt(120, rep * 100 + i) for i in range(nd)]))
        if rep: xs.append(nd / (time.perf_counter() - t0))
    report(f"C.rerank {nd} docs pairs/s", xs)
