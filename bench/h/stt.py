# usage: stt.py URL MODEL ; /v1/audio/transcriptions on 10s/60s/10min wavs; cold (first) and warm (median of 5); WER vs reference
import sys, urllib.request, uuid, jiwer, re
from common import *
# STT_LANGUAGE set: the request names the language (no detection pass); unset: the server detects it.
LANGUAGE = os.environ.get("STT_LANGUAGE", "")
def LANG_PART(b): return f'Content-Disposition: form-data; name="language"\r\n\r\n{LANGUAGE}\r\n--{b}\r\n' if LANGUAGE else ""
url, model = sys.argv[1], sys.argv[2]
D = os.environ["BENCH_DATA"]
def norm(s): return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()
def send(path):
    b = uuid.uuid4().hex; data = open(path, "rb").read()
    body = (f'--{b}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n--{b}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n--{b}\r\n{LANG_PART(b)}Content-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode() + data + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(url, body, {"Content-Type": "multipart/form-data; boundary=" + b, "Authorization": "Bearer " + KEY})
    t0 = time.perf_counter(); r = json.loads(urllib.request.urlopen(req, timeout=3600).read()); return time.perf_counter() - t0, r.get("text", "")
for name, dur in (("10s", 10), ("60s", 60), ("10min", 600)):
    ref = open(f"{D}/{name}.txt").read(); ts = []
    for i in range(6):
        t, hyp = send(f"{D}/{name}.wav"); ts.append(t)
        if i == 0: cold = t; wer = jiwer.wer(" ".join(norm(ref)), " ".join(norm(hyp)))
    w = ts[1:]
    print(f"D.stt {name}: cold {cold:.2f}s warm median {med(w):.2f}s RTF {med(w)/dur:.4f} WER {wer:.3f}", flush=True)
