import os
import socket
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sandbox  # noqa: E402

OK, MSG = sandbox.available()


@unittest.skipUnless(OK, f"sandbox unavailable: {MSG}")
class SandboxTests(unittest.TestCase):
    def test_plain_code_runs(self):
        r = sandbox.run_script("print(2 + 2)")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "4"))

    def test_network_is_denied(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        script = f"import socket\ns = socket.socket()\ntry:\n    s.connect(('127.0.0.1', {port}))\n    print('CONNECTED')\nexcept OSError as e:\n    print('DENIED', type(e).__name__)\n"
        try:
            r = sandbox.run_script(script)
        finally:
            srv.close()
        self.assertIn("DENIED", r.stdout)
        self.assertNotIn("CONNECTED", r.stdout)

    def test_write_outside_tmp_is_denied(self):
        with tempfile.TemporaryDirectory() as other:
            target = os.path.join(os.path.realpath(other), "evil.txt")
            script = f"try:\n    open({target!r}, 'w').write('x')\n    print('WROTE')\nexcept OSError as e:\n    print('DENIED', type(e).__name__)\n"
            r = sandbox.run_script(script)
            self.assertIn("DENIED", r.stdout)
            self.assertFalse(os.path.exists(target))

    def test_write_inside_tmp_is_allowed(self):
        r = sandbox.run_script("open('inside.txt', 'w').write('x')\nprint(open('inside.txt').read())")
        self.assertEqual(r.stdout.strip(), "x")

    def test_fork_is_denied(self):
        r = sandbox.run_script("import os\ntry:\n    os.fork()\n    print('FORKED')\nexcept OSError:\n    print('DENIED')\n")
        self.assertIn("DENIED", r.stdout)

    def test_timeout_kills(self):
        r = sandbox.run_script("while True:\n    pass", timeout_s=1.0)
        self.assertTrue(r.timed_out)
        self.assertLess(r.seconds, 5)

    def test_memory_limit_kills_or_fails(self):
        r = sandbox.run_script("x = bytearray(3 << 30)\nfor i in range(0, len(x), 4096):\n    x[i] = 1\nprint('ALLOCATED')", timeout_s=20, mem_mb=256)
        self.assertNotIn("ALLOCATED", r.stdout)

    def test_function_tests_pass_and_fail(self):
        cases = [[[2, 3], 5], [[0, 0], 0]]
        good = sandbox.run_function_tests("def add(a, b):\n    return a + b\n", "add", cases)
        bad = sandbox.run_function_tests("def add(a, b):\n    return a - b\n", "add", cases)
        self.assertEqual((good["passed"], good["total"]), (2, 2))
        self.assertEqual(bad["passed"], 1)
        self.assertIn("expected", bad["error"])

    def test_function_tests_survive_crash_and_sys_exit(self):
        cases = [[[1], 1]]
        self.assertEqual(sandbox.run_function_tests("def f(x):\n    raise ValueError('boom')\n", "f", cases)["passed"], 0)
        self.assertEqual(sandbox.run_function_tests("import sys\nsys.exit(3)\n", "f", cases)["passed"], 0)
        self.assertEqual(sandbox.run_function_tests("def g(x):\n    return x\n", "f", cases)["passed"], 0)

    def test_function_tests_cannot_see_hidden_cases(self):
        code = "import os\nLEFT = sorted(os.listdir('.'))\ndef f(x):\n    return LEFT\n"
        got = sandbox.run_function_tests(code, "f", [[[1], ["launch.py", "main.py", "stderr.txt", "stdout.txt"]]])
        self.assertEqual(got["passed"], 1, got)

    def test_infinite_loop_in_function(self):
        got = sandbox.run_function_tests("def f(x):\n    while True:\n        pass\n", "f", [[[1], 1]], timeout_s=1.0)
        self.assertEqual(got["passed"], 0)
        self.assertTrue(got["timed_out"])


if __name__ == "__main__":
    unittest.main()
