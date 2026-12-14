# usage: switch.py URL MODEL1,MODEL2,MODEL3,MODEL4 ; round-robin tiny chat requests, time per request (first token) for 3 full cycles
import sys
from common import *
url, models = sys.argv[1], sys.argv[2].split(",")
ts = []
for cyc in range(4):
    for m in models:
        ttft, tot, *_ = stream(url, dict(model=m, max_tokens=8, temperature=0, messages=[{"role": "user", "content": f"Say hi {cyc}"}]), 900)
        if cyc: ts.append((m, tot))
for m in models: report(f"H.switch ->{m} total", [t for mm, t in ts if mm == m], "s")
report("H.switch all", [t for _, t in ts], "s")
