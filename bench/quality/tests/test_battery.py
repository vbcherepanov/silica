import inspect
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import battery  # noqa: E402
import grade  # noqa: E402
import sandbox  # noqa: E402
import t_code  # noqa: E402


class BatteryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = battery.build()

    def test_composition(self):
        counts = {c: sum(1 for t in self.tasks if t["cat"] == c) for c in battery.CATEGORIES}
        self.assertEqual(counts, dict(arith=40, logic=40, code=40, tools=40, struct=40))

    def test_deterministic(self):
        self.assertEqual(battery.digest(battery.build()), battery.digest(self.tasks))
        self.assertNotEqual(battery.digest(battery.build(1)), battery.digest(self.tasks))

    def test_json_serializable_and_unique(self):
        json.dumps(self.tasks)
        self.assertEqual(len({t["id"] for t in self.tasks}), len(self.tasks))

    def test_reference_answers_pass_their_own_graders(self):
        for t in self.tasks:
            g = t["grader"]
            if g["kind"] == "number":
                reply = dict(text=f"Answer: {g['answer']}", tool_calls=[])
            elif g["kind"] == "names":
                reply = dict(text="Answer: " + ", ".join(g["answer"]), tool_calls=[])
            elif g["kind"] == "tools":
                reply = dict(text="", tool_calls=[dict(name=c["name"], arguments=json.dumps(c["arguments"])) for c in g["calls"]])
            elif g["kind"] == "struct":
                reply = dict(text=json.dumps(g["expected"]), tool_calls=[])
            else:
                continue
            self.assertTrue(grade.grade(t, reply)["passed"], t["id"])

    def test_wrong_answers_fail(self):
        for t in self.tasks:
            g = t["grader"]
            if g["kind"] == "number":
                self.assertFalse(grade.grade(t, dict(text=f"Answer: {g['answer'] + 1}", tool_calls=[]))["passed"])
            if g["kind"] == "struct":
                bad = dict(g["expected"])
                key = next(iter(bad))
                v = bad[key]
                bad[key] = v + "x" if isinstance(v, str) else (not v) if isinstance(v, bool) else v + 1 if isinstance(v, (int, float)) else v + [None]
                self.assertFalse(grade.grade(t, dict(text=json.dumps(bad), tool_calls=[]))["passed"], t["id"])

    def test_tool_tasks_offer_the_needed_tools(self):
        for t in self.tasks:
            if t["cat"] == "tools":
                offered = {x["function"]["name"] for x in t["request"]["tools"]}
                self.assertTrue({c["name"] for c in t["grader"]["calls"]} <= offered, t["id"])

    @unittest.skipUnless(sandbox.available()[0], "sandbox unavailable")
    def test_every_code_reference_passes_and_a_stub_fails(self):
        by_name = {fn.__name__: fn for fn, *_ in t_code.PROBLEMS}
        for t in (x for x in self.tasks if x["cat"] == "code"):
            func = t["grader"]["func"]
            src = inspect.getsource(by_name[func])
            ref = f"import collections, heapq, math, re, bisect, itertools\nROMAN = {t_code.ROMAN!r}\n" + src
            self.assertTrue(grade.grade(t, dict(text="```python\n" + ref + "\n```", tool_calls=[]))["passed"], func)
            stub = f"def {func}(*a):\n    return None\n"
            self.assertFalse(grade.grade(t, dict(text="```python\n" + stub + "```", tool_calls=[]))["passed"], func)


if __name__ == "__main__":
    unittest.main()
