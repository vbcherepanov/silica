# usage: long_ctx.py URL MODEL  [sizes comma] ; prompt of ~N tokens built from a fixed vocabulary text, unique per run (seed) so no accidental cache hit
import sys, random, json
from common import *
url, model = sys.argv[1], sys.argv[2]
sizes = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1024,8192,32768,131072").split(",")]
KW = json.loads(os.environ.get("EXTRAS", '{"chat_template_kwargs":{"enable_thinking":false}}'))
WORDS = open(os.path.join(os.path.dirname(__file__), "words.txt")).read().split()
def prompt(n_tokens, seed):
    rnd = random.Random(seed); n_words = int(n_tokens / 1.35)   # ~1.35 tok/word for this list; real count is read from usage
    return " ".join(rnd.choice(WORDS) for _ in range(n_words))
def ask(text, seed_tail="Summarise the text above in one sentence."):
    return dict(model=model, max_tokens=16, temperature=0, messages=[{"role": "user", "content": text + "\n\n" + seed_tail}], **KW)
RUNS = int(os.environ.get("RUNS", "5"))
for n in sizes:
    t, pt = [], 0
    try:
        for i in range(RUNS):
            ttft, tot, ct, pt = stream(url, ask(prompt(n, 1000 + i)), 3600); t.append(ttft)
        report(f"A.ttft prompt~{n} (usage prompt_tokens={pt})", t, "s")
        # continuation: same prefix, new short turn (cached TTFT)
        base = prompt(n, 7); stream(url, ask(base, "Question 0?"), 3600); c = []
        for i in range(RUNS):
            ttft, *_ = stream(url, ask(base, f"Question {i+1}: what is the first word?"), 3600); c.append(ttft)
        report(f"A.continuation cached prompt~{n}", c, "s")
    except Exception as e:
        print(f"A.LIMIT at ~{n} tokens: {type(e).__name__} {e}", flush=True); break
for par, n in [(4, 8192), (8, 8192), (4, 32768)]:
    try:
        w = []
        for rep in range(3):
            t0 = time.perf_counter()
            with cf.ThreadPoolExecutor(par) as ex:
                rs = list(ex.map(lambda k: stream(url, ask(prompt(n, 5000 + rep * 100 + k)), 3600), range(par)))
            w.append((med([r[0] for r in rs]), max(r[0] for r in rs), time.perf_counter() - t0))
        print(f"A.parallel {par}x{n}: ttft p50 {med([x[0] for x in w]):.2f}s max {med([x[1] for x in w]):.2f}s wall {med([x[2] for x in w]):.2f}s", flush=True)
    except Exception as e:
        print(f"A.LIMIT parallel {par}x{n}: {type(e).__name__} {e}", flush=True)
