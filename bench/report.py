# usage: report.py [results dir] [chat subdir] ; builds REPORT.md: silica against every other server, percent difference per request
import glob, json, os, re, statistics, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CHAT = sys.argv[2] if len(sys.argv) > 2 else "chat"
OURS = "silica"
KINDS = ["plain", "short", "long_prompt", "multi_turn", "json_schema", "tool_call"]
# Speech recognition runs one model per server, so each silica file is compared with the server holding the same model.
STT_PAIRS = [("silica-whisper-ggml", "whispercpp"), ("silica-whisper-mlx", "mlx-audio-whisper"), ("silica-parakeet", "mlx-audio-parakeet")]
NUM = r"([0-9]+(?:\.[0-9]+)?)"
# (line pattern, [(metric suffix, group, higher is better)])
MODAL_LINES = [
    (rf"^B\.embed (.+) texts/s: median {NUM}", [("texts/s", 2, True)]),
    (rf"^C\.rerank (.+) pairs/s: median {NUM}", [("pairs/s", 2, True)]),
    (rf"^F\.vision (.+) ttft: median {NUM}s", [("first token, s", 2, False)]),
    (rf"^F\.vision (.+) decode tok/s: median {NUM}", [("tok/s", 2, True)]),
    (rf"^F\.vision (4 parallel .+): ttft p50 {NUM}s wall {NUM}s", [("first token p50, s", 2, False), ("all done, s", 3, False)]),
    (rf"^D\.stt (.+): cold {NUM}s warm median {NUM}s RTF {NUM} WER {NUM}", [("warm, s", 3, False), ("word error rate", 5, False)]),
    (rf"^E\.tts (.+): first-byte {NUM}s RTF {NUM}", [("first sound, s", 2, False), ("time per second of audio", 3, False)]),
    (rf"^G\.image (.+): first {NUM}s warm median {NUM}s", [("warm, s per image", 3, False)]),
    (rf"^H\.switch (.+) total: median {NUM}s", [("s", 2, False)]),
    (rf"^H\.switch (all): median {NUM}s", [("median, s", 2, False)]),
]


def pct(ours, other, higher_better):
    if not ours or not other:
        return None
    return (ours / other - 1) * 100 if higher_better else (other / ours - 1) * 100


def fmt_pct(p):
    return "—" if p is None else f"{p:+.0f} %"


def fmt_num(v):
    if v is None:
        return "—"
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 0.1 else f"{v:.3f}"


def engine_of(tag):
    return tag.split(".")[0]


def chat_tables(set_dir):
    rows = {}  # (kind, clients) -> engine -> list of rows
    for path in sorted(glob.glob(os.path.join(set_dir, "*.json"))):
        engine = engine_of(os.path.basename(path)[: -len(".json")])
        for r in json.load(open(path)):
            rows.setdefault((r["kind"], r["clients"]), {}).setdefault(engine, []).append(r)
    if not rows:
        return []
    engines = sorted({e for cell in rows.values() for e in cell} - {OURS})
    out = []
    for kind in [k for k in KINDS if any(key[0] == k for key in rows)]:
        out += [f"### {kind}", "", "Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.", ""]
        out.append("| clients | silica (rounds) | " + " | ".join(engines) + " | best other | silica vs best | first token p50, ms: silica / best other |")
        out.append("|---|---|" + "---|" * len(engines) + "---|---|---|")
        for clients in sorted(key[1] for key in rows if key[0] == kind):
            cell = rows[(kind, clients)]
            ours = cell.get(OURS, [])
            ours_tps = [r["tok_s"] for r in ours if r["ok"]]
            ours_mean = statistics.mean(ours_tps) if ours_tps else None
            others = {}
            for e in engines:
                good = [r for r in cell.get(e, []) if r["ok"] and not r["err"] and r.get("valid", r["ok"]) == r["ok"]]
                others[e] = max(good, key=lambda r: r["tok_s"]) if good else None
            best = max((e for e in engines if others[e]), key=lambda e: others[e]["tok_s"], default=None)
            cols = []
            for e in engines:
                rs = cell.get(e, [])
                if not rs:
                    cols.append("—")
                    continue
                r = max(rs, key=lambda x: x["tok_s"])
                bad = f" ({r['err']} / {r['ok'] - r.get('valid', r['ok'])})" if r["err"] or r.get("valid", r["ok"]) != r["ok"] else ""
                cols.append(fmt_num(r["tok_s"]) + bad)
            ours_txt = " / ".join(fmt_num(v) for v in ours_tps) if ours_tps else "—"
            ours_bad = sum(r["err"] + r["ok"] - r.get("valid", r["ok"]) for r in ours)
            if ours_bad:
                ours_txt += f" ({ours_bad} bad)"
            # A round where every request failed has no first-token time.
            ours_ttft = [r["ttft_p50_ms"] for r in ours if r["ttft_p50_ms"] is not None]
            ttft_ours = statistics.mean(ours_ttft) if ours_ttft else None
            ttft = f"{fmt_num(ttft_ours)} / {fmt_num(others[best]['ttft_p50_ms'])}" if best and ours else "—"
            out.append(
                f"| {clients} | {ours_txt} | " + " | ".join(cols) + f" | {best or '—'} | "
                f"{fmt_pct(pct(ours_mean, others[best]['tok_s'] if best else None, True))} | {ttft} |"
            )
        out.append("")
    return out


def modal_metrics(path):
    found = {}
    for line in open(path, errors="replace"):
        for pattern, metrics in MODAL_LINES:
            m = re.match(pattern, line.strip())
            if m:
                for suffix, group, higher in metrics:
                    found[f"{m.group(1)}, {suffix}"] = (float(m.group(group)), higher)
                break
    return found


def modal_tables(modal_dir):
    files = {}  # scenario -> engine -> list of metric dicts (one per round)
    for path in sorted(glob.glob(os.path.join(modal_dir, "*.txt"))):
        scenario, _, tag = os.path.basename(path)[: -len(".txt")].partition("_")
        metrics = modal_metrics(path)
        if metrics:
            files.setdefault(scenario, {}).setdefault(engine_of(tag), []).append(metrics)
    out = []
    for scenario, engines in files.items():
        pairs = STT_PAIRS if scenario == "stt" else [(OURS, e) for e in sorted(engines) if e != OURS]
        for ours_name, other_name in pairs:
            if ours_name not in engines or other_name not in engines:
                continue
            out += [f"### {scenario}: {ours_name} vs {other_name}", "", f"| request | {ours_name} (rounds) | {other_name} | difference |", "|---|---|---|---|"]
            for label, (_, higher) in engines[ours_name][0].items():
                ours = [m[label][0] for m in engines[ours_name] if label in m]
                other = [m[label][0] for m in engines[other_name] if label in m]
                other_value = statistics.mean(other) if other else None
                difference = "—" if "error rate" in label else fmt_pct(pct(statistics.mean(ours), other_value, higher))
                out.append(f"| {label} | {' / '.join(fmt_num(v) for v in ours)} | {fmt_num(other_value)} | {difference} |")
            out.append("")
    return out


def main():
    out = ["# silica against other servers", "", "Difference is silica relative to the other server: plus means silica is faster. For times it is how many percent longer the other server takes.", ""]
    for set_dir in sorted(glob.glob(os.path.join(ROOT, CHAT, "*"))):
        tables = chat_tables(set_dir)
        if tables:
            out += [f"## Chat, model set {os.path.basename(set_dir)}", ""] + tables
    modal = modal_tables(os.path.join(ROOT, "modal"))
    if modal:
        out += ["## Other request types", ""] + modal
    target = os.path.join(ROOT, "REPORT.md" if CHAT == "chat" else f"REPORT-{CHAT}.md")
    with open(target, "w") as f:
        f.write("\n".join(out) + "\n")
    sys.stdout.write(f"{target}: {len(out)} lines\n")


if __name__ == "__main__":
    main()
