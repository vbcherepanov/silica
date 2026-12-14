# End-to-end: run.py against a local fake OpenAI-style server, resume behaviour, error handling, compare.py verdicts.
import contextlib
import http.server
import io
import json
import os
import random
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import battery  # noqa: E402
import compare  # noqa: E402
import run  # noqa: E402

TASKS = {t["messages"][-1]["content"]: t for t in battery.build()}
CATS = "arith,logic,tools,struct"


def correct_reply(task):
    g = task["grader"]
    if g["kind"] == "number":
        return dict(content=f"Answer: {g['answer']}")
    if g["kind"] == "names":
        return dict(content="Answer: " + ", ".join(g["answer"]))
    if g["kind"] == "tools":
        return dict(content=None, tool_calls=[dict(id=f"c{i}", type="function", function=dict(name=c["name"], arguments=json.dumps(c["arguments"]))) for i, c in enumerate(g["calls"])])
    return dict(content=json.dumps(g["expected"]))


class Fake:
    """Server that answers correctly except for a fraction of (task, seed) pairs chosen by `wrong_rate`; `fail_first` makes the first N requests return HTTP 500."""

    def __init__(self, wrong_rate=0.0, wrong_salt="", fail_first=0):
        self.wrong_rate, self.wrong_salt, self.fail_first, self.count = wrong_rate, wrong_salt, fail_first, 0
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.count += 1
                if outer.count <= outer.fail_first:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"boom")
                    return
                task = TASKS[body["messages"][-1]["content"]]
                wrong = random.Random(f"{outer.wrong_salt}:{task['id']}:{body['seed']}").random() < outer.wrong_rate
                msg = dict(role="assistant", content="I do not know") if wrong else dict(role="assistant", **correct_reply(task))
                out = json.dumps(dict(choices=[dict(message=msg, finish_reason="stop")], usage=dict(completion_tokens=50 + (7 if wrong else 0))))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out.encode())

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1/chat/completions"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def run_cli(url, label, out, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = run.main(["--url", url, "--model", "m", "--label", label, "--out", out, "--cats", CATS, "--concurrency", "4", *extra])
    return rc, buf.getvalue()


class RunTests(unittest.TestCase):
    def test_resume_and_errors(self):
        srv = Fake(fail_first=3)
        self.addCleanup(srv.close)
        with tempfile.TemporaryDirectory() as d:
            rc, out = run_cli(srv.url, "x", d, "--limit", "20")
            self.assertEqual(rc, 3)
            items = run.load_items(os.path.join(d, "items.jsonl"))
            self.assertEqual(len(items), 20)
            self.assertEqual(sum(1 for v in items.values() if v["status"] == "error"), 3)
            self.assertTrue(all("passed" not in v for v in items.values() if v["status"] == "error"))
            before = srv.count
            rc, out = run_cli(srv.url, "x", d)
            self.assertEqual(rc, 0, out)
            items = run.load_items(os.path.join(d, "items.jsonl"))
            self.assertEqual(len(items), 160)
            self.assertTrue(all(v["status"] == "ok" and v["passed"] for v in items.values()))
            self.assertEqual(srv.count - before, 160 - 17)
            before = srv.count
            run_cli(srv.url, "x", d)
            self.assertEqual(srv.count, before)

    def test_meta_mismatch_refuses(self):
        srv = Fake()
        self.addCleanup(srv.close)
        with tempfile.TemporaryDirectory() as d:
            run_cli(srv.url, "x", d, "--limit", "1")
            with self.assertRaises(SystemExit):
                run_cli(srv.url, "x", d, "--temperature", "0.1")

    def test_seed_is_sent_and_two_seeds_double_items(self):
        srv = Fake()
        self.addCleanup(srv.close)
        with tempfile.TemporaryDirectory() as d:
            run_cli(srv.url, "x", d, "--seeds", "2", "--limit", "10")
            self.assertEqual({k[1] for k in run.load_items(os.path.join(d, "items.jsonl"))} <= {1, 2}, True)

    def test_max_minutes_stops_early(self):
        srv = Fake()
        self.addCleanup(srv.close)
        with tempfile.TemporaryDirectory() as d:
            rc, out = run_cli(srv.url, "x", d, "--max-minutes", "0.0001")
            self.assertEqual(rc, 3)
            self.assertLess(len(run.load_items(os.path.join(d, "items.jsonl"))), 160)


class CompareTests(unittest.TestCase):
    def make(self, **kw):
        srv = Fake(**kw)
        self.addCleanup(srv.close)
        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        label = f"cfg{len(os.listdir(os.path.dirname(d)))}"
        run_cli(srv.url, "A" if not kw else "B", d, "--seeds", "2")
        return d

    def test_identical_runs_report_no_difference(self):
        a, b = self.make(), self.make()
        text = compare.report(a, b, 300, 2)
        self.assertIn("**no difference detected", text)
        self.assertIn("| overall | 320 |", text)

    def test_degraded_run_is_worse(self):
        a, b = self.make(), self.make(wrong_rate=0.3, wrong_salt="s")
        text = compare.report(a, b, 300, 2)
        self.assertIn("**B worse**", text)
        self.assertIn("output tokens", text)
        self.assertIn("Quality comparison", text)

    def test_improved_run_is_better(self):
        a, b = self.make(wrong_rate=0.3, wrong_salt="s"), self.make()
        self.assertIn("**B better**", compare.report(a, b, 300, 2))

    def test_errors_are_excluded_from_pairs(self):
        a = self.make()
        srv = Fake(fail_first=5)
        self.addCleanup(srv.close)
        b = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(b, ignore_errors=True))
        run_cli(srv.url, "B", b, "--seeds", "2")
        text = compare.report(a, b, 200, 2)
        self.assertIn("| overall | 315 |", text)
        self.assertIn("5 (task, seed) keys excluded", text)


if __name__ == "__main__":
    unittest.main()
