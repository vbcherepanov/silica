# usage: mix.py URL MODEL NAME   (env: EXTRAS json, API_KEY, KINDS, LEVELS, LEVELS_PLAIN, LEVELS_LONG, OUT)
# Chat ladder over several request kinds. For every kind and client level: N clients send one streamed request each,
# all started together. Reports total tok/s over the wall time, TTFT p50/p95, errors, and (for structured kinds) validity.
import concurrent.futures as cf
import json
import os
import random
import statistics as st
import sys
import time
import urllib.error
import urllib.request

url, model, name = sys.argv[1], sys.argv[2], sys.argv[3]
EXTRAS = json.loads(os.environ.get("EXTRAS", "{}"))
KEY = os.environ.get("API_KEY", "sk-local")
LEVELS_PLAIN = [int(x) for x in os.environ.get("LEVELS_PLAIN", "1,2,4,8,16,32,64,128").split(",")]
LEVELS = [int(x) for x in os.environ.get("LEVELS", "1,8,32,128").split(",")]
LEVELS_LONG = [int(x) for x in os.environ.get("LEVELS_LONG", "1,8,32").split(",")]  # kinds with a long prompt: prefill dominates
LONG_KINDS = ("long_prompt", "multi_turn")
KINDS = os.environ.get("KINDS", "plain,short,long_prompt,multi_turn,json_schema,tool_call").split(",")
OUT = os.environ.get("OUT")
REQUEST_TIMEOUT_S = 1800
WORDS = open(os.path.join(os.path.dirname(__file__), "words.txt")).read().split()
TOPICS = ["a lighthouse keeper", "a mountain railway", "an old bookshop", "a river ferry", "a desert observatory", "a harbour market", "a winter orchard", "a night bakery"]
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}, "required": ["name", "age", "city"], "additionalProperties": False}
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
PEOPLE = [("Ann", 30, "Paris"), ("Boris", 41, "Riga"), ("Chen", 27, "Osaka"), ("Dana", 55, "Lima"), ("Emil", 19, "Oslo"), ("Fatima", 36, "Cairo")]


def filler(n_words, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n_words))


def build(kind, k):
    """One request body of the given kind; k makes every request in a level distinct (no accidental cache hit)."""
    if kind == "plain":
        return dict(max_tokens=256, temperature=0.7, messages=[{"role": "user", "content": f"Write a long detailed story about {TOPICS[k % len(TOPICS)]}, part {k}."}])
    if kind == "short":
        return dict(max_tokens=48, temperature=0, messages=[{"role": "user", "content": f"In one sentence, what is {k + 3} times {k + 7}?"}])
    if kind == "long_prompt":
        return dict(max_tokens=128, temperature=0, messages=[{"role": "user", "content": filler(1500, 9000 + k) + "\n\nList five words from the text above and say what they have in common."}])
    if kind == "multi_turn":
        msgs = [{"role": "system", "content": "You are a concise assistant."}]
        for t in range(6):
            msgs += [{"role": "user", "content": f"Turn {t} of chat {k}: tell me a fact about {TOPICS[(k + t) % len(TOPICS)]}."}, {"role": "assistant", "content": filler(60, k * 100 + t)}]
        msgs.append({"role": "user", "content": "Now summarise our conversation in three sentences."})
        return dict(max_tokens=128, temperature=0, messages=msgs)
    if kind == "json_schema":
        n, a, c = PEOPLE[k % len(PEOPLE)]
        return dict(max_tokens=96, temperature=0, response_format={"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": SCHEMA}},
                    messages=[{"role": "user", "content": f"{n} is {a + k % 7} years old and lives in {c}. Extract the person."}])
    if kind == "tool_call":
        return dict(max_tokens=96, temperature=0, tools=[TOOL], messages=[{"role": "user", "content": f"What is the weather in {PEOPLE[k % len(PEOPLE)][2]} right now? Request {k}."}])
    raise ValueError(f"unknown request kind: {kind}")


def valid(kind, text, tool_args):
    if kind == "json_schema":
        try:
            d = json.loads(text)
        except ValueError:
            return False
        return isinstance(d, dict) and set(d) == {"name", "age", "city"} and isinstance(d["age"], int)
    if kind == "tool_call":
        try:
            return "city" in json.loads(tool_args)
        except ValueError:
            return False
    return True


def one(kind, k):
    body = dict(build(kind, k), model=model, stream=True, stream_options={"include_usage": True}, **EXTRAS)
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.perf_counter()
    ttft, toks, ptoks, text, targs = None, 0, 0, [], []
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:
            for line in r:
                if not line.startswith(b"data: {"):
                    continue
                ev = json.loads(line[6:])
                if ev.get("error"):
                    return dict(err=str(ev["error"])[:160])
                if ev.get("usage"):
                    toks = ev["usage"].get("completion_tokens", toks)
                    ptoks = ev["usage"].get("prompt_tokens", ptoks)
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = d.get("content") or ""
                    calls = d.get("tool_calls") or []
                    if ttft is None and (piece or calls or d.get("reasoning_content") or d.get("reasoning")):
                        ttft = time.perf_counter() - t0
                    text.append(piece)
                    for c in calls:
                        targs.append((c.get("function") or {}).get("arguments") or "")
    except urllib.error.HTTPError as e:
        return dict(err=f"HTTP {e.code}: {e.read()[:140].decode(errors='replace')}")
    except Exception as e:
        return dict(err=f"{type(e).__name__}: {e}"[:160])
    if ttft is None or toks == 0:
        return dict(err="empty answer (no tokens or no usage)")
    return dict(ttft=ttft, total=time.perf_counter() - t0, toks=toks, ptoks=ptoks, ok=valid(kind, "".join(text), "".join(targs)))


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


rows = []
for kind in KINDS:
    for n in (LEVELS_PLAIN if kind == "plain" else LEVELS_LONG if kind in LONG_KINDS else LEVELS):
        one(kind, 900000 + n)  # warm-up outside the timed window
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(n) as ex:
            res = list(ex.map(lambda k: one(kind, n * 1000 + k), range(n)))
        wall = time.perf_counter() - t0
        good = [r for r in res if "err" not in r]
        errs = [r["err"] for r in res if "err" in r]
        row = dict(server=name, model=model, kind=kind, clients=n, ok=len(good), err=len(errs), wall_s=round(wall, 2),
                   tok_s=round(sum(r["toks"] for r in good) / wall, 1) if good else 0.0,
                   ttft_p50_ms=int(1e3 * st.median([r["ttft"] for r in good])) if good else None,
                   ttft_p95_ms=int(1e3 * pct([r["ttft"] for r in good], 0.95)) if good else None,
                   prompt_tokens=int(st.median([r["ptoks"] for r in good])) if good else None,
                   valid=sum(1 for r in good if r["ok"]), first_error=errs[0] if errs else None)
        rows.append(row)
        print(f"{name} {kind:11s} clients={n:3d} ok={row['ok']:3d} err={row['err']:3d} valid={row['valid']:3d} total={row['tok_s']:7.1f} tok/s  ttft p50={row['ttft_p50_ms']} ms p95={row['ttft_p95_ms']} ms  prompt={row['prompt_tokens']}" + (f"  first error: {errs[0]}" if errs else ""), flush=True)
        if OUT:
            with open(OUT, "w") as f:
                json.dump(rows, f, indent=1)
        if not good:
            break  # this kind is not served at this level; higher levels would only repeat the failure
