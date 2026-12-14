"""End-to-end sweep of every gateway route against every model folder. Stdlib + curl only."""
import base64
import json
import os
import struct
import subprocess
import sys
import time
import zlib

U = sys.argv[1]
OUT = sys.argv[2]
FOX = sys.argv[3]
os.makedirs(OUT, exist_ok=True)
rows = []


def curl(args, timeout=900):
    t = time.time()
    p = subprocess.run(
        ["curl", "-s", "-m", str(timeout), "-w", "\n%{http_code} %{time_starttransfer}"] + args,
        capture_output=True,
    )
    body, _, tail = p.stdout.rpartition(b"\n")
    parts = tail.decode().split()
    code = int(parts[0]) if parts else 0
    ttfb = float(parts[1]) if len(parts) > 1 else 0.0
    return code, body, time.time() - t, ttfb


def post(path, payload, timeout=900):
    return curl([U + path, "-H", "Content-Type: application/json", "-d", json.dumps(payload)], timeout)


def form(path, fields, timeout=900):
    args = [U + path]
    for k, v in fields:
        args += ["-F" if v.startswith("@") else "--form-string", f"{k}={v}"]
    return curl(args, timeout)


def rec(model, feature, ok, detail, secs):
    detail = str(detail)
    rows.append((model, feature, "PASS" if ok else "FAIL", f"{secs:.2f}s", detail))
    print(f"{'PASS' if ok else 'FAIL'} | {model:16} | {feature:34} | {secs:6.2f}s | {detail}", flush=True)


def j(body):
    try:
        return json.loads(body)
    except Exception:
        return {"_raw": body[:200].decode("utf-8", "replace")}


def err(d):
    e = d.get("error")
    return (str(e.get("code") or e.get("type") or "") + ": " + str(e.get("message") or "")[:110]) if isinstance(e, dict) else str(d)[:140]


def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def chat_tests(m, long_ok=True):
    c, b, s, _ = post("/v1/chat/completions", {"model": m, "max_tokens": 24, "temperature": 0, "messages": [{"role": "user", "content": "Reply with the single word: ready"}]})
    d = j(b)
    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content", "") if c == 200 else ""
    rec(m, "chat", c == 200 and d.get("model") == m and d.get("usage", {}).get("completion_tokens", 0) > 0, repr(txt[:40]) if c == 200 else err(d), s)

    c, b, s, ttfb = curl([U + "/v1/chat/completions", "-N", "-H", "Content-Type: application/json", "-d", json.dumps({"model": m, "max_tokens": 48, "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": "Count from 1 to 10."}]})])
    lines = [x for x in b.decode("utf-8", "replace").split("\n") if x.startswith("data: ")]
    rec(m, "chat stream (SSE, usage, DONE)", c == 200 and len(lines) > 3 and lines[-1].strip() == "data: [DONE]" and '"usage"' in b.decode("utf-8", "replace"), f"{len(lines)} events, first byte {ttfb:.2f}s", s)

    c, b, s, _ = post("/v1/chat/completions", {"model": m, "max_tokens": 64, "temperature": 0, "stop": ["5"], "messages": [{"role": "user", "content": "Write the digits 1 2 3 4 5 6 7 8 9 separated by spaces, nothing else."}]})
    d = j(b)
    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content", "") if c == 200 else ""
    rec(m, "chat stop sequence", c == 200 and "5" not in txt and "6" not in txt, repr(txt[:40]) if c == 200 else err(d), s)

    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    c, b, s, _ = post("/v1/chat/completions", {"model": m, "max_tokens": 200, "temperature": 0, "tools": tools, "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]})
    d = j(b)
    tc = (d.get("choices") or [{}])[0].get("message", {}).get("tool_calls") if c == 200 else None
    rec(m, "chat tool call", bool(tc) and tc[0]["function"]["name"] == "get_weather" and "Paris" in tc[0]["function"]["arguments"], (tc[0]["function"]["arguments"][:50] if tc else ("no tool call: " + err(d) if c != 200 else "no tool call")), s)

    c, b, s, _ = post("/v1/chat/completions", {"model": m, "max_tokens": 700, "temperature": 0, "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "Return a JSON object with keys name and age for a person named Ann aged 30."}]})
    d = j(b)
    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content", "") if c == 200 else ""
    try:
        okj = isinstance(json.loads(txt), dict)
    except Exception:
        okj = False
    rec(m, "chat JSON mode", c == 200 and okj, txt[:50].replace("\n", " ") if c == 200 else err(d), s)

    c, b, s, _ = post("/v1/completions", {"model": m, "max_tokens": 8, "temperature": 0, "prompt": "The capital of France is"})
    d = j(b)
    rec(m, "text completion", c == 200 and bool((d.get("choices") or [{}])[0].get("text")), repr((d.get("choices") or [{}])[0].get("text", "")[:30]) if c == 200 else err(d), s)

    c, b, s, _ = post("/tokenize", {"model": m, "prompt": "hello world"})
    d = j(b)
    toks = d.get("tokens") or []
    c2, b2, s2, _ = post("/detokenize", {"model": m, "tokens": toks})
    rec(m, "tokenize + detokenize", c == 200 and c2 == 200 and j(b2).get("prompt") == "hello world", f"{len(toks)} tokens" if c == 200 else err(d), s + s2)

    if long_ok:
        import concurrent.futures as cf

        def one(i):
            return post("/v1/chat/completions", {"model": m, "max_tokens": 32, "messages": [{"role": "user", "content": f"Say the number {i} and stop."}]})

        t = time.time()
        with cf.ThreadPoolExecutor(8) as ex:
            res = list(ex.map(one, range(8)))
        okc = sum(1 for r in res if r[0] == 200)
        rec(m, "8 parallel chats", okc == 8, f"{okc}/8 ok", time.time() - t)


def vision_tests(m):
    img = base64.b64encode(png(64, 64, (220, 20, 20))).decode()
    c, b, s, _ = post("/v1/chat/completions", {"model": m, "max_tokens": 20, "temperature": 0, "messages": [{"role": "user", "content": [{"type": "text", "text": "What is the main color of this image? One word."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}]}]})
    d = j(b)
    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content", "") if c == 200 else ""
    rec(m, "image in chat", c == 200 and "red" in txt.lower(), repr(txt[:40]) if c == 200 else err(d), s)
    img2 = base64.b64encode(png(64, 64, (20, 20, 220))).decode()
    c, b, s, _ = post("/v1/chat/completions", {"model": m, "max_tokens": 30, "temperature": 0, "messages": [{"role": "user", "content": [{"type": "text", "text": "Name the color of the first image and of the second image."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img2}}]}]})
    d = j(b)
    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content", "") if c == 200 else ""
    rec(m, "two images in chat", c == 200 and "red" in txt.lower() and "blue" in txt.lower(), repr(txt[:60]) if c == 200 else err(d), s)


def embed_tests(m):
    c, b, s, _ = post("/v1/embeddings", {"model": m, "input": ["a cat sits on the mat", "a kitten rests on the rug", "quarterly revenue grew"]})
    d = j(b)
    if c == 200:
        v = [x["embedding"] for x in d["data"]]
        dot = lambda a, b_: sum(x * y for x, y in zip(a, b_))
        rec(m, "embeddings (3 texts)", dot(v[0], v[1]) > dot(v[0], v[2]), f"dim {len(v[0])}, near {dot(v[0], v[1]):.2f} far {dot(v[0], v[2]):.2f}", s)
    else:
        rec(m, "embeddings (3 texts)", False, err(d), s)
    c, b, s, _ = post("/v1/embeddings", {"model": m, "input": [f"sentence number {i} about topic {i % 7}" for i in range(256)]})
    d = j(b)
    rec(m, "embeddings batch of 256", c == 200 and len(d.get("data", [])) == 256, f"{256 / s:.0f} texts/s" if c == 200 else err(d), s)
    c, b, s, _ = post("/v1/embeddings", {"model": m, "input": "hello", "encoding_format": "base64"})
    d = j(b)
    rec(m, "embeddings base64 format", c == 200 and isinstance(d["data"][0]["embedding"], str), "ok" if c == 200 else err(d), s)
    c, b, s, _ = post("/v1/embeddings", {"model": m, "input": "hello", "dimensions": 256})
    d = j(b)
    rec(m, "embeddings dimensions=256", (c == 200 and len(d["data"][0]["embedding"]) == 256) or c == 400, "256 dims" if c == 200 else "refused: " + err(d), s)


def rerank_tests(m):
    c, b, s, _ = post("/v1/rerank", {"model": m, "query": "What is the capital of France?", "documents": ["Berlin is the capital of Germany.", "Paris is the capital of France.", "Bananas are yellow."]})
    d = j(b)
    res = d.get("results") or []
    rec(m, "rerank", c == 200 and res and res[0]["index"] == 1, str([(r["index"], round(r["relevance_score"], 2)) for r in res]) if c == 200 else err(d), s)
    c, b, s, _ = post("/v1/rerank", {"model": m, "query": "capital of France", "top_n": 1, "documents": ["Paris is in France."] + [f"Unrelated text number {i}." for i in range(63)]})
    d = j(b)
    rec(m, "rerank 64 documents, top_n", c == 200 and len(d.get("results", [])) == 1 and d["results"][0]["index"] == 0, f"{64 / s:.0f} pairs/s" if c == 200 else err(d), s)


def asr_tests(m, wav, expect, lang):
    c, b, s, _ = form("/v1/audio/transcriptions", [("model", m), ("language", lang), ("file", "@" + wav)])
    d = j(b)
    txt = d.get("text", "")
    dur = d.get("usage", {}).get("seconds", 0)
    rec(m, f"transcription ({lang})", c == 200 and expect.lower() in txt.lower(), (f"{dur / s:.1f}x realtime incl. load; " + repr(txt[:50])) if c == 200 else err(d), s)
    c, b, s, _ = form("/v1/audio/transcriptions", [("model", m), ("language", lang), ("file", "@" + wav)])
    d = j(b)
    rec(m, "transcription warm", c == 200, f"{d.get('usage', {}).get('seconds', 0) / s:.1f}x realtime" if c == 200 else err(d), s)
    c, b, s, _ = form("/v1/audio/transcriptions", [("model", m), ("response_format", "verbose_json"), ("timestamp_granularities[]", "word"), ("file", "@" + wav)])
    d = j(b)
    rec(m, "word timestamps", (c == 200 and bool(d.get("words"))) or c == 400, f"{len(d.get('words', []))} words" if c == 200 else "refused: " + err(d), s)
    for fmt, mark in (("srt", "-->"), ("vtt", "WEBVTT"), ("text", "")):
        c, b, s, _ = form("/v1/audio/transcriptions", [("model", m), ("response_format", fmt), ("file", "@" + wav)])
        rec(m, f"format {fmt}", c == 200 and mark in b.decode("utf-8", "replace") and not b.startswith(b"{"), b.decode("utf-8", "replace")[:40].replace("\n", " "), s)
    c, b, s, _ = form("/v1/audio/translations", [("model", m), ("file", "@" + wav)])
    d = j(b)
    rec(m, "translation to English", c == 200 or c == 400, repr(d.get("text", "")[:40]) if c == 200 else "refused: " + err(d), s)


def tts_tests(m, text, lang, voice=None, clone=None):
    p = {"model": m, "input": text, "response_format": "wav"}
    if lang:
        p["language"] = lang
    if voice:
        p["voice"] = voice
    wav = os.path.join(OUT, f"{m}.wav")
    c, b, s, ttfb = curl([U + "/v1/audio/speech", "-H", "Content-Type: application/json", "-d", json.dumps(p), "-o", wav])
    size = os.path.getsize(wav) if os.path.exists(wav) else 0
    head = open(wav, "rb").read(300) if size else b""
    ok = c == 200 and head[:4] == b"RIFF"
    secs = max(size - 44, 0) / 48000
    rec(m, f"speech ({lang or 'default'})", ok, (f"{secs:.1f}s audio, first byte {ttfb:.2f}s, {secs / s:.1f}x realtime incl. load") if ok else err(j(head)), s)
    if not ok:
        return None
    c, b, s, ttfb = curl([U + "/v1/audio/speech", "-H", "Content-Type: application/json", "-d", json.dumps(p), "-o", wav])
    size = os.path.getsize(wav)
    secs = max(size - 44, 0) / 48000
    rec(m, "speech warm", c == 200, f"{secs:.1f}s audio, first byte {ttfb:.2f}s, {secs / s:.1f}x realtime", s)
    p2 = dict(p, response_format="pcm", stream_format="sse")
    c, b, s, _ = curl([U + "/v1/audio/speech", "-N", "-H", "Content-Type: application/json", "-d", json.dumps(p2)])
    n = b.count(b"speech.audio.delta")
    rec(m, "speech SSE stream", c == 200 and n >= 1 and b"speech.audio.done" in b, f"{n} audio chunks", s)
    c, b, s, _ = post("/v1/audio/speech", dict(p, speed=1.5))
    rec(m, "speech speed=1.5", c == 200 or c == 400, "ok" if c == 200 else "refused: " + err(j(b)), s)
    c, b, s, _ = post("/v1/audio/speech", dict(p, language="xx"))
    rec(m, "unknown language refused", c == 400, err(j(b)) if c != 200 else "accepted an unknown language", s)
    return wav


def main():
    c, b, s, _ = curl([U + "/v1/models"])
    d = j(b)
    ids = {x["id"]: x for x in d.get("data", [])}
    kinds = {k: (v.get("silica") or {}).get("kind") for k, v in ids.items()}
    print("models:", kinds, flush=True)
    rec("-", "model list has no paths", "/Volumes" not in b.decode() and "/private" not in b.decode(), f"{len(ids)} models", s)

    for m, k in sorted(kinds.items()):
        if k == "chat":
            chat_tests(m)
        if k == "vision":
            chat_tests(m, long_ok=False)
            vision_tests(m)
        if k == "embedding":
            embed_tests(m)
        if k == "rerank":
            rerank_tests(m)

    ru_wav = None
    for m, k in sorted(kinds.items()):
        if k != "tts":
            continue
        if m == "chatterbox":
            c, b, s, _ = form("/v1/audio/voices", [("name", "fox-voice"), ("file", "@" + FOX)])
            rec(m, "store a voice", c in (200, 201), j(b).get("id", err(j(b))), s)
            c, b, s, _ = curl([U + "/v1/audio/voices"])
            rec(m, "list voices", c == 200 and b"fox-voice" in b, "listed", s)
            c, b, s, _ = post("/v1/audio/speech", {"model": m, "input": "No sample."})
            rec(m, "cloning without sample refused", c == 400, err(j(b)), s)
            tts_tests(m, "This sentence is spoken in a cloned voice, and it is long enough to measure speed.", "en", voice="fox-voice")
            wav = os.path.join(OUT, "chatterbox-inline.wav")
            c, b, s, _ = curl([U + "/v1/audio/speech", "-o", wav, "--form-string", f"model={m}", "--form-string", "input=Inline sample cloning works.", "--form-string", "response_format=wav", "-F", "reference_audio=@" + FOX])
            rec(m, "cloning with inline sample", c == 200 and open(wav, "rb").read(4) == b"RIFF", "wav", s)
            c, b, s, _ = curl([U + "/v1/audio/voices/fox-voice", "-X", "DELETE"])
            rec(m, "delete voice", c in (200, 204), "deleted" if c in (200, 204) else err(j(b)), s)
        elif m == "qwen-tts":
            ru_wav = tts_tests(m, "Привет! Сегодня хорошая погода для прогулки по лесу, и медведь вышел из берлоги.", "ru")
            c, b, s, _ = post("/v1/audio/speech", {"model": m, "input": "I am very happy today.", "language": "en", "instructions": "Speak in a cheerful, excited tone."})
            rec(m, "speech with instructions", c == 200, "ok" if c == 200 else err(j(b)), s)
        elif m == "kugel":
            tts_tests(m, "Dobar dan, kako ste danas?", "sr")
        else:
            tts_tests(m, "The quick brown fox jumps over the lazy dog near the riverbank. Then it runs across the field.", "en")
            c, b, s, _ = post("/v1/audio/speech", {"model": m, "input": "こんにちは、元気ですか。", "language": "ja", "response_format": "wav"})
            rec(m, "speech Japanese", c == 200, "ok" if c == 200 else err(j(b)), s)
            c, b, s, _ = post("/v1/audio/speech", {"model": m, "input": "привет", "language": "ru"})
            rec(m, "Russian refused (no such language)", c == 400, err(j(b)), s)

    for m, k in sorted(kinds.items()):
        if k != "asr":
            continue
        asr_tests(m, FOX, "quick brown fox", "en")
        if ru_wav and m.startswith("whisper"):
            c, b, s, _ = form("/v1/audio/transcriptions", [("model", m), ("language", "ru"), ("file", "@" + ru_wav)])
            d = j(b)
            rec(m, "transcription (ru, from our TTS)", c == 200 and ("медвед" in d.get("text", "").lower() or "погода" in d.get("text", "").lower()), repr(d.get("text", "")[:60]) if c == 200 else err(d), s)

    for m, k in sorted(kinds.items()):
        if k != "image":
            continue
        c, b, s, _ = post("/v1/images/generations", {"model": m, "prompt": "a red fox sitting in a snowy forest, photo", "size": "512x512", "seed": 7})
        d = j(b)
        okp = False
        if c == 200:
            raw = base64.b64decode(d["data"][0]["b64_json"])
            open(os.path.join(OUT, "fox.png"), "wb").write(raw)
            okp = raw[:4] == b"\x89PNG"
        rec(m, "image 512x512", okp, f"{len(raw) // 1024} KiB png" if okp else err(d), s)
        c, b, s, _ = curl([U + "/v1/images/generations", "-N", "-H", "Content-Type: application/json", "-d", json.dumps({"model": m, "prompt": "a blue teapot", "size": "512x512", "stream": True})])
        rec(m, "image with progress stream", c == 200 and b"b64_json" in b, f"{b.count(b'data: ')} events", s)
        c, b, s, _ = post("/v1/images/generations", {"model": m, "prompt": "x", "size": "4096x4096"})
        rec(m, "oversize image refused", c == 400, err(j(b)), s)

    # request routing across kinds without naming a model
    c, b, s, _ = post("/v1/embeddings", {"input": "hello"})
    rec("auto", "embeddings without model", c == 200 and kinds.get(j(b).get("model")) == "embedding", str(j(b).get("model")) if c == 200 else err(j(b)), s)
    c, b, s, _ = post("/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
    rec("auto", "chat without model", c == 200 and kinds.get(j(b).get("model")) in ("chat", "vision"), str(j(b).get("model")) if c == 200 else err(j(b)), s)
    img = base64.b64encode(png(32, 32, (0, 200, 0))).decode()
    c, b, s, _ = post("/v1/chat/completions", {"model": "auto", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "text", "text": "Color?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}]}]})
    rec("auto", "image request goes to vision model", c == 200 and kinds.get(j(b).get("model")) == "vision", str(j(b).get("model")) if c == 200 else err(j(b)), s)
    c, b, s, _ = form("/v1/audio/transcriptions", [("file", "@" + FOX)])
    rec("auto", "transcription without model", c == 200, repr(j(b).get("text", "")[:30]) if c == 200 else err(j(b)), s)
    # wrong kind
    emb = next((m for m, k in kinds.items() if k == "embedding"), None)
    chat = next((m for m, k in kinds.items() if k == "chat"), None)
    if emb and chat:
        c, b, s, _ = post("/v1/chat/completions", {"model": emb, "messages": [{"role": "user", "content": "hi"}]})
        rec(emb, "chat to embedding model refused", c == 400, err(j(b)), s)
        c, b, s, _ = post("/v1/embeddings", {"model": chat, "input": "hi"})
        rec(chat, "embeddings to chat model refused", c == 400, err(j(b)), s)
    # switching: alternate requests across kinds
    seq = [(m, k) for m, k in sorted(kinds.items()) if k in ("chat", "embedding", "rerank", "vision")] * 2
    t = time.time()
    okn = 0
    for m, k in seq:
        if k == "embedding":
            c, b, s, _ = post("/v1/embeddings", {"model": m, "input": "switch"})
        elif k == "rerank":
            c, b, s, _ = post("/v1/rerank", {"model": m, "query": "a", "documents": ["a", "b"]})
        else:
            c, b, s, _ = post("/v1/chat/completions", {"model": m, "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]})
        okn += c == 200
    rec("switch", f"{len(seq)} alternating requests", okn == len(seq), f"{okn}/{len(seq)} ok", time.time() - t)

    fails = [r for r in rows if r[2] == "FAIL"]
    print(f"\nTOTAL {len(rows)} checks, {len(rows) - len(fails)} passed, {len(fails)} failed", flush=True)
    json.dump(rows, open(os.path.join(OUT, "results.json"), "w"), ensure_ascii=False, indent=1)


main()
