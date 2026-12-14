# Category "logic": ordering, attribute-assignment and knights-and-knaves puzzles. Every puzzle is generated together with a brute-force
# check that its answer is unique, then clues are pruned until none is redundant.
import itertools
import random

FORMAT = "Think step by step, then finish with a final line of the form `Answer: <answer>`."
NAMES = ["Alice", "Bruno", "Chloe", "Dmitri", "Elena", "Farid", "Greta", "Hugo", "Iris", "Jonas"]
ATTEMPTS = 5000


def _prune(clues, still_unique, r):
    """Drop clues in random order while the answer stays unique."""
    clues = list(clues)
    for c in r.sample(clues, len(clues)):
        rest = [x for x in clues if x is not c]
        if still_unique(rest):
            clues = rest
    return clues


# ---- ordering: N people in a row ----
def _order_clues(names, perm, r):
    pos = {n: perm.index(n) for n in names}
    n = len(names)
    x, y = r.sample(names, 2)
    kind = r.choice(["left", "imm", "adj", "notadj", "at", "notat", "end", "notend", "between"])
    px, py = pos[x], pos[y]
    if kind == "left" and px < py:
        return (f"{x} stands somewhere to the left of {y}.", lambda p, x=x, y=y: p[x] < p[y])
    if kind == "imm" and py == px + 1:
        return (f"{x} stands immediately to the left of {y}.", lambda p, x=x, y=y: p[y] == p[x] + 1)
    if kind == "adj" and abs(px - py) == 1:
        return (f"{x} and {y} stand next to each other.", lambda p, x=x, y=y: abs(p[x] - p[y]) == 1)
    if kind == "notadj" and abs(px - py) > 1:
        return (f"{x} and {y} do not stand next to each other.", lambda p, x=x, y=y: abs(p[x] - p[y]) > 1)
    if kind == "at":
        return (f"{x} is in position {px + 1} (counting from the left, starting at 1).", lambda p, x=x, k=px: p[x] == k)
    k = r.randrange(n)
    if kind == "notat" and k != px:
        return (f"{x} is not in position {k + 1}.", lambda p, x=x, k=k: p[x] != k)
    if kind == "end" and px in (0, n - 1):
        return (f"{x} is at one of the two ends of the row.", lambda p, x=x, n=n: p[x] in (0, n - 1))
    if kind == "notend" and px not in (0, n - 1):
        return (f"{x} is not at either end of the row.", lambda p, x=x, n=n: p[x] not in (0, n - 1))
    if kind == "between" and abs(px - py) >= 2:
        m = abs(px - py) - 1
        return (f"Exactly {m} {'person' if m == 1 else 'people'} stand between {x} and {y}.", lambda p, x=x, y=y, m=m: abs(p[x] - p[y]) == m + 1)
    return None


def ordering(r, n):
    names = r.sample(NAMES, n)
    perm = r.sample(names, n)
    asked = r.randrange(n)
    sols = [dict(zip(p, range(n))) for p in itertools.permutations(names)]
    answers = lambda ss: {next(k for k, v in s.items() if v == asked) for s in ss}
    clues = []
    live = sols
    while len(answers(live)) > 1:
        c = _order_clues(names, perm, r)
        if c is None:
            continue
        nxt = [s for s in live if c[1](s)]
        if len(nxt) < len(live):
            clues.append(c)
            live = nxt
    clues = _prune(clues, lambda cs: len(answers([s for s in sols if all(c[1](s) for c in cs)])) == 1, r)
    text = (f"{n} people ({', '.join(names)}) stand in a row, in positions 1 to {n} from left to right. Clues:\n"
            + "\n".join(f"- {c[0]}" for c in clues) + f"\n\nWho stands in position {asked + 1}?")
    return text, [perm[asked]]


# ---- assignment: people x attributes ----
ATTRS = {"pet": (["cat", "dog", "parrot", "rabbit", "fish"], "owns the {v}", "does not own the {v}"),
         "drink": (["tea", "coffee", "milk", "juice", "water"], "drinks {v}", "does not drink {v}"),
         "sport": (["tennis", "chess", "golf", "rowing", "judo"], "plays {v}", "does not play {v}"),
         "colour": (["red", "blue", "green", "yellow", "black"], "likes the colour {v}", "does not like the colour {v}")}


def assignment(r, n_people, n_attrs):
    people = r.sample(NAMES, n_people)
    attrs = r.sample(sorted(ATTRS), n_attrs)
    vals = {a: r.sample(ATTRS[a][0], n_people) for a in attrs}
    truth = {a: dict(zip(people, vals[a])) for a in attrs}
    perms = list(itertools.permutations(range(n_people)))
    sols = [dict(zip(attrs, combo)) for combo in itertools.product(perms, repeat=n_attrs)]
    owner = lambda s, a, v: people[s[a].index(vals[a].index(v))]
    qa = r.choice(attrs)
    qv = r.choice(vals[qa])
    answers = lambda ss: {owner(s, qa, qv) for s in ss}

    def holder(s, a, v):
        return s[a].index(vals[a].index(v))

    def make_clue():
        kind = r.choice(["is", "not", "same", "diff"])
        a = r.choice(attrs)
        if kind in ("is", "not"):
            p = r.choice(people)
            v = r.choice(vals[a])
            true = truth[a][p] == v
            if kind == "is" and true and (a, v) != (qa, qv):
                return (f"{p} {ATTRS[a][1].format(v=v)}.", lambda s, p=p, a=a, v=v: holder(s, a, v) == people.index(p))
            if kind == "not" and not true:
                return (f"{p} {ATTRS[a][2].format(v=v)}.", lambda s, p=p, a=a, v=v: holder(s, a, v) != people.index(p))
            return None
        b = r.choice([x for x in attrs if x != a]) if len(attrs) > 1 else None
        if b is None:
            return None
        va, vb = r.choice(vals[a]), r.choice(vals[b])
        same = next(p for p in people if truth[a][p] == va) == next(p for p in people if truth[b][p] == vb)
        who_a = f"The person who {ATTRS[a][1].format(v=va)}"
        if kind == "same" and same:
            return (f"{who_a} also {ATTRS[b][1].format(v=vb)}.", lambda s, a=a, b=b, va=va, vb=vb: holder(s, a, va) == holder(s, b, vb))
        if kind == "diff" and not same:
            return (f"{who_a} is not the person who {ATTRS[b][1].format(v=vb)}.", lambda s, a=a, b=b, va=va, vb=vb: holder(s, a, va) != holder(s, b, vb))
        return None

    clues, live = [], sols
    while len(answers(live)) > 1:
        c = make_clue()
        if c is None:
            continue
        nxt = [s for s in live if c[1](s)]
        if len(nxt) < len(live):
            clues.append(c)
            live = nxt
    clues = _prune(clues, lambda cs: len(answers([s for s in sols if all(c[1](s) for c in cs)])) == 1, r)
    what = ", ".join(f"{a} ({'/'.join(sorted(vals[a]))})" for a in attrs)
    text = (f"{', '.join(people)} each have exactly one item of each kind, and no two people share the same item of a kind. The kinds are: {what}. Clues:\n"
            + "\n".join(f"- {c[0]}" for c in clues) + f"\n\nWho {ATTRS[qa][1].format(v=qv)}?")
    return text, [next(p for p in people if truth[qa][p] == qv)]


# ---- knights and knaves ----
def knights(r, n):
    names = r.sample(NAMES, n)
    forms = [
        ("{a} is a knight.", lambda k, a, b: k[a]),
        ("{a} is a knave.", lambda k, a, b: not k[a]),
        ("{a} and {b} are both knights.", lambda k, a, b: k[a] and k[b]),
        ("At least one of {a} and {b} is a knave.", lambda k, a, b: not k[a] or not k[b]),
        ("{a} and {b} are of the same type.", lambda k, a, b: k[a] == k[b]),
        ("{a} and {b} are of different types.", lambda k, a, b: k[a] != k[b]),
        ("Exactly one of {a} and {b} is a knight.", lambda k, a, b: k[a] != k[b]),
    ]
    worlds = [dict(zip(names, bits)) for bits in itertools.product([True, False], repeat=n)]
    for _ in range(ATTEMPTS):
        said = []
        for i in range(n):
            text, fn = r.choice(forms)
            a, b = r.sample([m for j, m in enumerate(names) if j != i], 2) if n > 2 else (names[(i + 1) % n], names[(i + 2) % n])
            said.append((names[i], text.format(a=a, b=b), (lambda k, fn=fn, a=a, b=b: fn(k, a, b))))
        ok = [w for w in worlds if all(w[who] == fn(w) for who, _, fn in said)]
        if len(ok) == 1:
            knights_ = [m for m in names if ok[0][m]]
            lines = "\n".join(f'- {who} says: "{t}"' for who, t, _ in said)
            text = (f"On an island every inhabitant is either a knight (always tells the truth) or a knave (always lies). {', '.join(names)} live there. "
                    f"Each says one thing:\n{lines}\n\nWho are the knights? List their names separated by commas, or write `none`.")
            return text, knights_ or ["none"]
    raise RuntimeError("no unique knights-and-knaves puzzle found")


PLAN = ([("ordering", dict(n=n)) for n in (4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7)]
        + [("assignment", dict(n_people=p, n_attrs=a)) for p, a in ((3, 2), (3, 2), (3, 3), (3, 3), (4, 2), (4, 2), (4, 2), (4, 3), (4, 3), (4, 3), (5, 2), (5, 2), (3, 3))]
        + [("knights", dict(n=n)) for n in (3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 5, 6)])
FUNCS = dict(ordering=ordering, assignment=assignment, knights=knights)


def build(seed):
    tasks, per_kind = [], {k: sum(1 for kk, _ in PLAN if kk == k) for k in FUNCS}
    seen = dict.fromkeys(FUNCS, 0)
    for i, (kind, kw) in enumerate(PLAN):
        text, answer = FUNCS[kind](random.Random(f"{seed}:logic:{kind}:{i}"), **kw)
        level = 1 + seen[kind] * 4 // per_kind[kind]
        seen[kind] += 1
        tasks.append(dict(id=f"logic-{kind}-{i:02d}", cat="logic", level=level, messages=[{"role": "user", "content": f"{text}\n\n{FORMAT}"}],
                          request={}, grader=dict(kind="names", answer=answer)))
    return tasks
