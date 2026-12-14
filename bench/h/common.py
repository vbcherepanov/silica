import json, time, urllib.request, statistics as st, sys, concurrent.futures as cf, os
KEY = os.environ.get("API_KEY", "sk-local")
def post(url, body, timeout=1800, raw=False):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read() if raw else json.loads(r.read())
def stream(url, body, timeout=1800):
    """returns (ttft_s, total_s, completion_tokens)"""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.perf_counter(); ttft = None; usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line.endswith(b"[DONE]"): continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            ch = d.get("choices") or []
            if ch and ttft is None and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content")):
                ttft = time.perf_counter() - t0
    return ttft, time.perf_counter() - t0, usage.get("completion_tokens", 0), usage.get("prompt_tokens", 0)
def med(xs): return st.median(xs) if xs else float("nan")
def report(name, xs, unit=""):
    print(f"{name}: median {med(xs):.3f}{unit} min {min(xs):.3f} max {max(xs):.3f} n={len(xs)}", flush=True)
