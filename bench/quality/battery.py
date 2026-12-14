# The task battery: ~200 self-contained tasks, deterministic from BATTERY_SEED. `python3 battery.py` prints composition and hash.
import hashlib
import json
import sys

import jschema
import t_arith
import t_code
import t_logic
import t_struct
import t_tools

BATTERY_SEED = 20261213
CATEGORIES = dict(arith=t_arith, logic=t_logic, code=t_code, tools=t_tools, struct=t_struct)


def build(seed=BATTERY_SEED):
    tasks = [t for mod in CATEGORIES.values() for t in mod.build(seed)]
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task ids")
    for t in tasks:
        if t["grader"]["kind"] == "struct":
            jschema.check_schema(t["grader"]["schema"])
        for tool in t["request"].get("tools", []):
            jschema.check_schema(tool["function"]["parameters"])
    return tasks


def digest(tasks):
    return hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()[:16]


if __name__ == "__main__":
    tasks = build()
    by_cat = {}
    for t in tasks:
        by_cat.setdefault(t["cat"], []).append(t)
    for cat, ts in by_cat.items():
        print(f"{cat:7s} {len(ts):3d} tasks, levels {[sum(1 for t in ts if t['level'] == lv) for lv in (1, 2, 3, 4)]}")
    print(f"total {len(tasks)} tasks, seed {BATTERY_SEED}, hash {digest(tasks)}")
    if "--dump" in sys.argv:
        json.dump(tasks, sys.stdout, indent=1)
