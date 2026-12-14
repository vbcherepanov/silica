import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import grade  # noqa: E402
import jschema  # noqa: E402
import sandbox  # noqa: E402

R = lambda text="", calls=None: dict(text=text, tool_calls=calls or [])


class NumberTests(unittest.TestCase):
    task = dict(grader=dict(kind="number", answer=1234))

    def check(self, text):
        return grade.grade(self.task, R(text))["passed"]

    def test_answer_line_variants(self):
        for t in ("so\nAnswer: 1234", "Answer: 1,234", "**Answer:** 1234.0", "answer = $1234 dollars", "Answer: 1234."):
            self.assertTrue(self.check(t), t)

    def test_last_answer_line_wins(self):
        self.assertTrue(self.check("Answer: 5\nwait, recomputed\nAnswer: 1234"))
        self.assertFalse(self.check("Answer: 1234\nactually\nAnswer: 5"))

    def test_wrong_and_missing(self):
        self.assertFalse(self.check("Answer: 1235"))
        self.assertFalse(self.check("no digits here"))
        self.assertFalse(self.check("Answer: 12.34"))

    def test_fallback_last_number(self):
        self.assertTrue(self.check("it is 7 then 1234"))
        self.assertFalse(self.check("it is 1234 then 7"))

    def test_think_block_ignored(self):
        self.assertTrue(self.check("<think>Answer: 5</think>Answer: 1234"))

    def test_negative(self):
        self.assertTrue(grade.grade(dict(grader=dict(kind="number", answer=-7)), R("Answer: -7"))["passed"])


class NamesTests(unittest.TestCase):
    def test_set_compare(self):
        t = dict(grader=dict(kind="names", answer=["Alice", "Bruno"]))
        for text, ok in (("Answer: Alice, Bruno", True), ("Answer: bruno and alice.", True), ("Answer: **Alice**", False),
                         ("Answer: Alice, Bruno, Chloe", False), ("Alice and Bruno", False)):
            self.assertEqual(grade.grade(t, R(text))["passed"], ok, text)

    def test_none(self):
        t = dict(grader=dict(kind="names", answer=["none"]))
        self.assertTrue(grade.grade(t, R("Answer: none"))["passed"])
        self.assertFalse(grade.grade(t, R("Answer: Alice"))["passed"])


class ToolTests(unittest.TestCase):
    task = dict(grader=dict(kind="tools", squash=["expression"], calls=[dict(name="get_weather", arguments=dict(city="Oslo", unit="celsius"))]))

    def call(self, name, args):
        return dict(name=name, arguments=json.dumps(args))

    def test_match_ignores_case_whitespace_and_number_type(self):
        self.assertTrue(grade.grade(self.task, R(calls=[self.call("get_weather", dict(unit="Celsius", city=" oslo "))]))["passed"])

    def test_wrong_name_extra_missing_arg(self):
        self.assertFalse(grade.grade(self.task, R(calls=[self.call("get_forecast", dict(city="Oslo", unit="celsius"))]))["passed"])
        self.assertFalse(grade.grade(self.task, R(calls=[self.call("get_weather", dict(city="Oslo", unit="celsius", days=1))]))["passed"])
        self.assertFalse(grade.grade(self.task, R(calls=[self.call("get_weather", dict(city="Oslo"))]))["passed"])

    def test_no_call_and_text_only(self):
        self.assertFalse(grade.grade(self.task, R("It is sunny."))["passed"])

    def test_bad_arguments_json(self):
        self.assertFalse(grade.grade(self.task, R(calls=[dict(name="get_weather", arguments="{city:")]))["passed"])

    def test_tag_fallback(self):
        text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo", "unit": "celsius"}}\n</tool_call>'
        self.assertTrue(grade.grade(self.task, R(text))["passed"])

    def test_parallel_calls_any_order_and_count(self):
        t = dict(grader=dict(kind="tools", calls=[dict(name="a", arguments={"x": 1}), dict(name="b", arguments={"y": 2})]))
        both = [self.call("b", {"y": 2}), self.call("a", {"x": 1.0})]
        self.assertTrue(grade.grade(t, R(calls=both))["passed"])
        self.assertFalse(grade.grade(t, R(calls=both[:1]))["passed"])
        self.assertFalse(grade.grade(t, R(calls=both + both[:1]))["passed"])

    def test_squash_expression(self):
        t = dict(grader=dict(kind="tools", squash=["expression"], calls=[dict(name="calculate", arguments=dict(expression="2 * (3 + 4)"))]))
        self.assertTrue(grade.grade(t, R(calls=[self.call("calculate", dict(expression="2*(3+4)"))]))["passed"])
        self.assertFalse(grade.grade(t, R(calls=[self.call("calculate", dict(expression="2*(3-4)"))]))["passed"])


class StructTests(unittest.TestCase):
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer", "minimum": 0}, "tags": {"type": "array", "items": {"type": "string"}}},
              "required": ["name", "n", "tags"], "additionalProperties": False}
    task = dict(grader=dict(kind="struct", schema=schema, expected=dict(name="Ann", n=3, tags=["a", "b"])))

    def check(self, text):
        return grade.grade(self.task, R(text))

    def test_correct_plain_and_fenced(self):
        self.assertTrue(self.check('{"name": "Ann", "n": 3, "tags": ["a", "b"]}')["passed"])
        self.assertTrue(self.check('```json\n{"name": "ann", "n": 3.0, "tags": ["a", "b"]}\n```')["passed"] is False)
        self.assertTrue(self.check('Here:\n```json\n{"name": "ann", "n": 3, "tags": ["a", "b"]}\n```')["passed"])

    def test_schema_violations(self):
        for text in ('{"name": "Ann", "n": "3", "tags": []}', '{"name": "Ann", "n": -1, "tags": []}', '{"name": "Ann", "n": 3}',
                     '{"name": "Ann", "n": 3, "tags": [], "x": 1}', '{"name": "Ann", "n": true, "tags": []}'):
            res = self.check(text)
            self.assertFalse(res["passed"], text)
            self.assertTrue(res["detail"].startswith("schema"), res)

    def test_wrong_values_and_order(self):
        self.assertFalse(self.check('{"name": "Ann", "n": 4, "tags": ["a", "b"]}')["passed"])
        self.assertFalse(self.check('{"name": "Ann", "n": 3, "tags": ["b", "a"]}')["passed"])

    def test_not_json(self):
        self.assertFalse(self.check("I cannot do that")["passed"])
        self.assertFalse(self.check("{broken")["passed"])


class SchemaValidatorTests(unittest.TestCase):
    def test_keywords(self):
        self.assertEqual(jschema.errors(5, {"type": "integer", "maximum": 4}), ["$: above maximum 4"])
        self.assertEqual(jschema.errors("x", {"enum": ["a"]}), ["$: 'x' not in ['a']"])
        self.assertEqual(jschema.errors(1.5, {"type": ["integer", "null"]}), ["$: expected ['integer', 'null'], got float"])
        self.assertEqual(jschema.errors([1, 2, 3], {"type": "array", "maxItems": 2}), ["$: more than 2 items"])

    def test_unknown_keyword_rejected(self):
        with self.assertRaises(ValueError):
            jschema.errors(1, {"type": "integer", "multipleOf": 2})


class CodeTests(unittest.TestCase):
    def test_extract(self):
        text = "Sure.\n```python\ndef other(): pass\n```\n```python\ndef f(x):\n    return x\n```"
        self.assertIn("def f", grade.extract_code(text, "f"))
        self.assertIsNone(grade.extract_code("no code", "f"))
        self.assertIn("def f", grade.extract_code("def f(x): return x", "f"))

    @unittest.skipUnless(sandbox.available()[0], "sandbox unavailable")
    def test_grade_code_end_to_end(self):
        task = dict(grader=dict(kind="code", func="add", cases=[[[1, 2], 3], [[0, 0], 0]]))
        good = grade.grade(task, R("```python\ndef add(a, b):\n    return a + b\n```"))
        bad = grade.grade(task, R("```python\ndef add(a, b):\n    return a * b\n```"))
        self.assertTrue(good["passed"])
        self.assertFalse(bad["passed"])
        self.assertFalse(grade.grade(task, R("no code"))["passed"])


if __name__ == "__main__":
    unittest.main()
