# Runs untrusted Python in a separate `python3 -I` process under macOS sandbox-exec: no network, no process forks, file writes
# only inside a fresh temp directory, wall-clock timeout, CPU/file-size rlimits inside the child, an RSS watchdog on the parent
# side (RLIMIT_AS is not enforced on macOS). If sandbox-exec is missing nothing is ever run unsandboxed.
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

PROFILE = """(version 1)
(allow default)
(deny network*)
(deny process-fork)
(deny file-write*)
(allow file-write* (subpath (param "TMP")) (literal "/dev/null") (literal "/dev/dtracehelper"))
"""
LAUNCHER = """import os, resource, runpy, sys
cpu, mem = int(os.environ["Q_CPU_S"]), int(os.environ["Q_MEM_B"])
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
try:
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
except (ValueError, OSError):
    sys.stderr.write("rlimit-as-unsupported\\n")
runpy.run_path("main.py", run_name="__main__")
"""
DRIVER = """import copy, io, json, os, sys
real_out = sys.stdout
src = open("solution.py").read()
spec = json.load(open("cases.json"))
os.remove("solution.py")
os.remove("cases.json")
res = {"passed": 0, "total": len(spec["cases"]), "error": None}
sys.stdout = io.StringIO()
try:
    ns = {"__name__": "solution"}
    exec(compile(src, "solution.py", "exec"), ns)
    fn = ns[spec["func"]]
    for args, expected in spec["cases"]:
        try:
            got = json.loads(json.dumps(fn(*copy.deepcopy(args))))
        except Exception as e:
            got, err = None, f"{type(e).__name__}: {e}"[:200]
        else:
            err = f"got {json.dumps(got)[:100]}, expected {json.dumps(expected)[:100]}"
        if got == expected and err.startswith("got"):
            res["passed"] += 1
        elif res["error"] is None:
            res["error"] = f"{spec['func']}({json.dumps(args)[:160]}): {err}"
except BaseException as e:
    res["error"] = f"{type(e).__name__}: {e}"[:300]
sys.stdout = real_out
print("@@RESULT@@" + json.dumps(res))
"""
OUTPUT_CAP = 65536
MEM_POLL_S = 0.1


@dataclasses.dataclass
class Result:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    mem_killed: bool = False
    seconds: float = 0.0


def _read(path):
    with open(path, "rb") as f:
        return f.read(OUTPUT_CAP).decode(errors="replace")


def _rss_kb(pid):
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 0


def _kill(proc):
    try:
        os.killpg(proc.pid, 9)
    except ProcessLookupError:
        return
    proc.wait()


def run_script(script, files=None, timeout_s=10.0, cpu_s=8, mem_mb=1024):
    """Run `script` as main.py in a sandboxed `python3 -I` with `files` ({name: text}) next to it. Never raises on child failure."""
    if shutil.which("sandbox-exec") is None:
        raise RuntimeError("sandbox-exec is not available; refusing to run code unsandboxed")
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="silica-q-"))
    try:
        for name, text in {"main.py": script, "launch.py": LAUNCHER, **(files or {})}.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp, "LANG": "en_US.UTF-8", "Q_CPU_S": str(cpu_s), "Q_MEM_B": str(mem_mb << 20)}
        cmd = ["sandbox-exec", "-D", f"TMP={tmp}", "-p", PROFILE, sys.executable, "-I", "launch.py"]
        t0 = time.monotonic()
        timed_out = mem_killed = False
        with open(os.path.join(tmp, "stdout.txt"), "wb") as fo, open(os.path.join(tmp, "stderr.txt"), "wb") as fe:
            proc = subprocess.Popen(cmd, cwd=tmp, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, start_new_session=True)
            while True:
                try:
                    proc.wait(timeout=MEM_POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - t0 > timeout_s:
                        timed_out = True
                    elif _rss_kb(proc.pid) > mem_mb * 1024:
                        mem_killed = True
                    else:
                        continue
                    _kill(proc)
                    break
        return Result(proc.returncode, _read(os.path.join(tmp, "stdout.txt")), _read(os.path.join(tmp, "stderr.txt")),
                      timed_out, mem_killed, time.monotonic() - t0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_AVAILABLE = None


def available():
    """(ok, message): whether sandboxed execution works on this machine. Cached."""
    global _AVAILABLE
    if _AVAILABLE is None:
        if shutil.which("sandbox-exec") is None:
            _AVAILABLE = (False, "sandbox-exec not found")
        else:
            r = run_script("print('sandbox-ok')", timeout_s=20)
            ok = r.returncode == 0 and "sandbox-ok" in r.stdout
            _AVAILABLE = (ok, "ok" if ok else f"sandbox self-test failed: rc={r.returncode} {r.stderr[-200:]}")
    return _AVAILABLE


def run_function_tests(code, func, cases, timeout_s=10.0, cpu_s=8, mem_mb=1024):
    """Run model-written `code`, call `func` on each [args, expected] case. Returns dict(passed, total, error, timed_out)."""
    r = run_script(DRIVER, {"solution.py": code, "cases.json": json.dumps({"func": func, "cases": cases})}, timeout_s, cpu_s, mem_mb)
    res = {"passed": 0, "total": len(cases), "error": None, "timed_out": r.timed_out}
    for line in r.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            res.update(json.loads(line[len("@@RESULT@@"):]))
            return res
    res["error"] = "timeout" if r.timed_out else "memory limit" if r.mem_killed else f"no result (rc={r.returncode}): {r.stderr[-200:].strip()}"
    return res
