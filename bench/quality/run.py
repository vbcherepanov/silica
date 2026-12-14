#!/usr/bin/env python3
# usage: run.py --url URL --model NAME --label LABEL --seeds N --out DIR [--concurrency 4] [--max-minutes M] [--cats a,b] [--limit N]
# One non-streamed chat request per (task, seed). Resumable: items already graded in DIR/items.jsonl are skipped; request errors are
# stored with status "error" (never counted as model failures) and retried on the next resume.
import argparse
import collections
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

import battery
import grade
import sandbox

REQUEST_TIMEOUT_S = 900


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True, help="chat completions URL")
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True, help="config label, e.g. bf16 or experts16")
    p.add_argument("--seeds", type=int, default=1, help="seeds 1..N")
    p.add_argument("--seed-from", type=int, default=1, help="first seed to run (to run one seed of a multi-seed plan: --seed-from 2 --seeds 2)")
    p.add_argument("--out", required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--extra", default="{}", help="JSON merged into every request body, e.g. chat_template_kwargs")
    p.add_argument("--max-minutes", type=float, default=0, help="stop starting new requests after this many minutes (0 = no limit)")
    p.add_argument("--cats", default="", help="comma-separated categories to run (default all)")
    p.add_argument("--limit", type=int, default=0, help="run at most N pending items (smoke tests)")
    return p.parse_args(argv)


def order(tasks, seeds, first=1):
    shuffled = sorted(tasks, key=lambda t: random.Random(f"{battery.BATTERY_SEED}:{t['id']}").random())
    return [(t, s) for s in range(first, seeds + 1) for t in shuffled]


def load_items(path):
    """Last record per (task_id, seed)."""
    items = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    items[(d["task_id"], d["seed"])] = d
    return items


def request(args, task, seed):
    body = dict(model=args.model, messages=task["messages"], max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
                seed=seed, stream=False, **task["request"], **json.loads(args.extra))
    req = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "sk-local")})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return dict(error=f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}")
    except (urllib.error.URLError, OSError, ValueError) as e:
        return dict(error=f"{type(e).__name__}: {e}"[:300])
    wall = time.perf_counter() - t0
    try:
        choice = data["choices"][0]
        msg = choice["message"]
        calls = [dict(name=c["function"]["name"], arguments=c["function"]["arguments"]) for c in msg.get("tool_calls") or []]
        return dict(text=msg.get("content") or "", tool_calls=calls, finish=choice.get("finish_reason"), tokens=data["usage"]["completion_tokens"], wall_s=round(wall, 3))
    except (KeyError, IndexError, TypeError) as e:
        return dict(error=f"malformed response ({type(e).__name__}: {e}): {json.dumps(data)[:200]}")


def one(args, task, seed):
    base = dict(task_id=task["id"], cat=task["cat"], level=task["level"], seed=seed)
    got = request(args, task, seed)
    if "error" in got:
        return dict(base, status="error", error=got["error"])
    try:
        verdict = grade.grade(task, got)
    except Exception as e:
        return dict(base, status="error", error=f"grader failed: {type(e).__name__}: {e}"[:300])
    return dict(base, status="ok", passed=verdict["passed"], detail=verdict["detail"], tokens=got["tokens"], wall_s=got["wall_s"],
                finish=got["finish"], answer=got["text"], tool_calls=got["tool_calls"])


def summary(items):
    ok = [d for d in items.values() if d["status"] == "ok"]
    rows = []
    for cat in battery.CATEGORIES:
        sel = [d for d in ok if d["cat"] == cat]
        if sel:
            rows.append(f"{cat:7s} {100 * sum(d['passed'] for d in sel) / len(sel):5.1f} %  ({sum(d['passed'] for d in sel)}/{len(sel)})")
    if ok:
        rows.append(f"overall {100 * sum(d['passed'] for d in ok) / len(ok):5.1f} %  ({sum(d['passed'] for d in ok)}/{len(ok)})")
    errors = sum(1 for d in items.values() if d["status"] == "error")
    return rows, errors


def main(argv=None):
    args = parse_args(argv)
    tasks = battery.build()
    digest = battery.digest(tasks)
    wanted = set(args.cats.split(",")) if args.cats else set(battery.CATEGORIES)
    skipped = []
    if "code" in wanted:
        ok, msg = sandbox.available()
        if not ok:
            print(f"SKIPPING category 'code': {msg}. Code is never run unsandboxed.", file=sys.stderr)
            wanted.discard("code")
            skipped.append("code")
    tasks = [t for t in tasks if t["cat"] in wanted]
    os.makedirs(args.out, exist_ok=True)
    sampling = dict(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, extra=json.loads(args.extra), stream=False)
    meta_path = os.path.join(args.out, "meta.json")
    meta = dict(label=args.label, model=args.model, url=args.url, battery_seed=battery.BATTERY_SEED, battery_hash=digest, sampling=sampling, seeds=args.seeds, skipped=skipped)
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        for key in ("label", "model", "battery_hash", "sampling"):
            if old.get(key) != meta[key]:
                sys.exit(f"{meta_path}: {key} differs from the earlier run ({old.get(key)!r} vs {meta[key]!r}); use a new --out")
        meta["seeds"] = max(old.get("seeds", 0), args.seeds)
        meta["skipped"] = sorted(set(old.get("skipped", [])) | set(skipped))
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)

    path = os.path.join(args.out, "items.jsonl")
    items = load_items(path)
    pending = [(t, s) for t, s in order(tasks, args.seeds, args.seed_from) if items.get((t["id"], s), {}).get("status") != "ok"]
    if args.limit:
        pending = pending[:args.limit]
    print(f"{args.label}: {len(tasks)} tasks x {args.seeds} seed(s); {len(pending)} pending, {len(items)} already recorded", flush=True)
    deadline = time.monotonic() + 60 * args.max_minutes if args.max_minutes else None
    lock, queue, done = threading.Lock(), collections.deque(pending), [0]
    t_start = time.monotonic()

    def worker():
        while True:
            with lock:
                if not queue or (deadline and time.monotonic() > deadline):
                    return
                task, seed = queue.popleft()
            rec = one(args, task, seed)
            with lock:
                with open(path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                items[(rec["task_id"], rec["seed"])] = rec
                done[0] += 1
                if done[0] % 20 == 0:
                    print(f"  {done[0]}/{len(pending)} done, {time.monotonic() - t_start:.0f} s", flush=True)

    with cf.ThreadPoolExecutor(max(1, args.concurrency)) as ex:
        for fut in [ex.submit(worker) for _ in range(max(1, args.concurrency))]:
            fut.result()
    rows, errors = summary(items)
    left = len(queue)
    print(f"finished in {time.monotonic() - t_start:.0f} s; {left} item(s) left, {errors} request error(s) on record")
    print("\n".join(rows))
    return 0 if left == 0 and errors == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
