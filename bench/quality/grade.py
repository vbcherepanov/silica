# Graders: exact rules, no model-based judging. grade(task, reply) -> dict(passed, detail).
# reply = dict(text=str, tool_calls=[dict(name=str, arguments=str)]).
import json
import re
from fractions import Fraction

import jschema
import sandbox

THINK = re.compile(r"<think>.*?</think>", re.S)
ANSWER = re.compile(r"^[\s>*_`#-]*answer\**\s*[:=]\s*(.+?)\s*$", re.I | re.M)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
FENCE = re.compile(r"```[ \t]*([\w+-]*)[ \t]*\n(.*?)```", re.S)
TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
NUM_TOL = 1e-6


def clean(text):
    return THINK.sub("", text or "").strip()


def final_answer(text):
    """Text after the last `Answer:` marker, or None."""
    found = ANSWER.findall(clean(text))
    return found[-1].strip(" *_`.") if found else None


def _to_number(token):
    return Fraction(token.replace(",", ""))


def grade_number(task, reply):
    text = clean(reply["text"])
    tail = final_answer(text)
    tokens = NUMBER.findall(tail) if tail is not None else []
    if tokens:
        got = _to_number(tokens[0])
    else:
        tokens = NUMBER.findall(text.replace("*", ""))
        if not tokens:
            return dict(passed=False, detail="no number in reply")
        got = _to_number(tokens[-1])
    want = task["grader"]["answer"]
    return dict(passed=abs(got - want) <= Fraction(NUM_TOL), detail=f"got {float(got):g}, want {want}")


def _names(tail):
    tail = re.sub(r"\band\b", ",", tail, flags=re.I)
    return {p.strip(" .*_`\"'").casefold() for p in re.split(r"[,;&/]", tail) if p.strip(" .*_`\"'")}


def grade_names(task, reply):
    tail = final_answer(reply["text"])
    if tail is None:
        return dict(passed=False, detail="no Answer line")
    got, want = _names(tail), {n.casefold() for n in task["grader"]["answer"]}
    return dict(passed=got == want, detail=f"got {sorted(got)}, want {sorted(want)}")


def extract_code(text, func):
    text = clean(text)
    blocks = [(lang, body) for lang, body in FENCE.findall(text)]
    wanted = [b for lang, b in blocks if re.search(rf"def\s+{re.escape(func)}\s*\(", b)]
    if wanted:
        return wanted[-1]
    if blocks:
        return blocks[-1][1]
    return text if re.search(rf"def\s+{re.escape(func)}\s*\(", text) else None


def grade_code(task, reply):
    g = task["grader"]
    code = extract_code(reply["text"], g["func"])
    if code is None:
        return dict(passed=False, detail="no code block")
    res = sandbox.run_function_tests(code, g["func"], g["cases"])
    return dict(passed=res["passed"] == res["total"], detail=f"{res['passed']}/{res['total']}" + (f" {res['error']}" if res["error"] else ""))


def _norm(value, squash, key=None):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 9)
    if isinstance(value, str):
        s = re.sub(r"\s+", " ", value).strip().casefold()
        return s.replace(" ", "") if key in squash else s
    if isinstance(value, list):
        return [_norm(v, squash) for v in value]
    if isinstance(value, dict):
        return {k: _norm(v, squash, k) for k, v in value.items()}
    return value


def parse_calls(reply):
    """Tool calls from the structured field; falls back to Qwen-style <tool_call> tags in the text. Returns (calls, error)."""
    raw = [(c["name"], c["arguments"]) for c in reply.get("tool_calls") or []]
    if not raw:
        for blob in TOOL_TAG.findall(clean(reply["text"])):
            try:
                d = json.loads(blob)
                raw.append((d["name"], json.dumps(d.get("arguments", {}))))
            except (ValueError, KeyError, TypeError):
                return [], "unparseable <tool_call> tag"
    calls = []
    for name, args in raw:
        try:
            parsed = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            return [], f"arguments of {name} are not JSON"
        if not isinstance(parsed, dict):
            return [], f"arguments of {name} are not an object"
        calls.append((name, parsed))
    return calls, None


def grade_tools(task, reply):
    g = task["grader"]
    calls, err = parse_calls(reply)
    if err:
        return dict(passed=False, detail=err)
    if not calls:
        return dict(passed=False, detail="no tool call")
    key = lambda c: json.dumps(c, sort_keys=True)
    got = sorted((key([n, _norm(a, g.get("squash", []))]) for n, a in calls))
    want = sorted((key([c["name"], _norm(c["arguments"], g.get("squash", []))]) for c in g["calls"]))
    return dict(passed=got == want, detail="match" if got == want else f"got {got}, want {want}"[:400])


def parse_json_reply(text):
    text = clean(text)
    m = FENCE.search(text)
    if m:
        text = m.group(2).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def grade_struct(task, reply):
    g = task["grader"]
    try:
        data = parse_json_reply(reply["text"])
    except ValueError as e:
        return dict(passed=False, detail=f"invalid JSON: {e}"[:200])
    errs = jschema.errors(data, g["schema"])
    if errs:
        return dict(passed=False, detail="schema: " + "; ".join(errs[:3]))
    ok = _norm(data, []) == _norm(g["expected"], [])
    return dict(passed=ok, detail="match" if ok else f"values differ: got {json.dumps(data)[:200]}")


GRADERS = dict(number=grade_number, names=grade_names, code=grade_code, tools=grade_tools, struct=grade_struct)


def grade(task, reply):
    return GRADERS[task["grader"]["kind"]](task, reply)
