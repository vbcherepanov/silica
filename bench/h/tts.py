# usage: tts.py URL MODEL VOICE ; time to first audio byte and RTF for 1 word / 1 sentence / 1 paragraph, warm (median of 5)
import sys, urllib.request, io, wave
from common import *
url, model, voice = sys.argv[1], sys.argv[2], sys.argv[3]
WAV_HEADER_BYTES = 44
TXT = {"word": "Hello.", "sentence": "The quick brown fox jumps over the lazy dog near the quiet river bank.",
       "paragraph": "Local speech synthesis should feel instant. When a sentence arrives, the first sound has to leave the speaker within a fraction of a second, and the rest must keep coming faster than anyone can listen to it. That is the only honest way to measure a voice engine, so every number here is taken after a warm-up request, with the same text, on a quiet machine."}
for k, text in TXT.items():
    f, rt = [], []
    for i in range(6):
        body = json.dumps(dict(model=model, input=text, voice=voice, response_format="wav")).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
        t0 = time.perf_counter(); r = urllib.request.urlopen(req, timeout=600); first = r.read(1); tf = time.perf_counter() - t0; rest = r.read(); tt = time.perf_counter() - t0
        data = first + rest
        # A streamed WAV carries a placeholder length in its header, so the duration comes from the byte count.
        with wave.open(io.BytesIO(data)) as w: dur = (len(data) - WAV_HEADER_BYTES) / (w.getframerate() * w.getnchannels() * w.getsampwidth())
        if i: f.append(tf); rt.append(tt / dur)
    print(f"E.tts {k}: first-byte {med(f):.3f}s RTF {med(rt):.3f} (audio {dur:.1f}s)", flush=True)
