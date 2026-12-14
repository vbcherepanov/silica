# Category "arith": ten word-problem templates x four difficulty levels, each with one exact integer answer.
import random
from fractions import Fraction

FORMAT = "Think step by step, then finish with a final line of the form `Answer: <number>` (digits only, no units)."
ATTEMPTS = 20000


def _retry(make):
    for _ in range(ATTEMPTS):
        out = make()
        if out is not None:
            return out
    raise RuntimeError("could not generate an integer instance")


def shop(r, lv):
    def make():
        kinds = r.sample(["pens", "notebooks", "folders", "markers", "staplers", "rulers", "erasers", "clips", "tapes"], 1 + lv if lv < 3 else 3 * lv - 3)
        qty = [r.randint(2, 6 + 6 * lv) for _ in kinds]
        price = [r.randint(2, 8 + 4 * lv) for _ in kinds]
        disc, coupon = r.choice([10, 20, 25, 40, 50]), r.randint(1, 5 * lv)
        ans = Fraction(sum(q * p for q, p in zip(qty, price)) * (100 - disc), 100) - coupon
        if ans.denominator != 1 or ans <= 0:
            return None
        parts = ", ".join(f"{q} {k} at ${p} each" for q, k, p in zip(qty, kinds, price))
        return f"Dana buys {parts}. The store takes {disc}% off the total, and then Dana uses a ${coupon} coupon. How many dollars does Dana pay?", ans
    return _retry(make)


def work(r, lv):
    def make():
        hours = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30]
        a, b = r.choice(hours), r.choice(hours)
        rate = Fraction(1, a) + Fraction(1, b)
        drain = ""
        if lv >= 2:
            c = r.choice(hours)
            rate -= Fraction(1, c)
            drain = f" A drain at the bottom would empty a full tank by itself in {c} hours and it is open the whole time."
        third = ""
        if lv >= 3:
            d = r.choice(hours)
            rate += Fraction(1, d)
            third = f" A third pump C that fills a tank in {d} hours also runs the whole time."
        if lv >= 4:
            e, g = r.choice(hours), r.choice(hours)
            rate += Fraction(1, e) - Fraction(1, g)
            third += f" A fourth pump D that fills a tank in {e} hours runs too, and a second drain that would empty a full tank in {g} hours is open as well."
        left = Fraction(1) if lv < 3 else Fraction(3, 4)
        start = "empty" if lv < 3 else "already one quarter full"
        if rate <= 0:
            return None
        minutes = 60 * left / rate
        if minutes.denominator != 1:
            return None
        return (f"Pump A fills a tank in {a} hours and pump B fills it in {b} hours.{drain}{third} The pumps start together on a tank that is {start}. "
                f"How many minutes until the tank is full?"), minutes
    return _retry(make)


def trains(r, lv):
    def make():
        dist = r.randint(10, 40 + 20 * lv) * 10
        s1, s2 = r.randint(4, 12 + 3 * lv) * 5, r.randint(4, 12 + 3 * lv) * 5
        delay = Fraction(0) if lv == 1 else Fraction(r.choice([1, 2, 3]) if lv < 4 else r.choice([30, 45, 90]), 1 if lv < 4 else 60)
        if s1 * delay >= dist:
            return None
        meet = delay + (dist - s1 * delay) / (s1 + s2)
        ans = s1 * meet
        if ans.denominator != 1:
            return None
        late = "" if lv == 1 else f" The second train leaves {delay if lv < 4 else int(delay * 60)} {'hours' if lv < 4 else 'minutes'} after the first."
        return (f"Two cities are {dist} km apart. A train leaves city A towards city B at {s1} km/h, and a train leaves city B towards city A at {s2} km/h.{late} "
                f"How many kilometres from city A do the trains meet?"), ans
    return _retry(make)


def ages(r, lv):
    x, k, n, g = r.randint(3, 12), r.randint(2, 3 + lv), r.randint(2, 5 * lv), r.randint(1, 6)
    if lv == 1:
        total = (x + n) + (k * x + n)
        return f"A father is {k} times as old as his son. In {n} years the sum of their ages will be {total}. How old is the son now?", Fraction(x)
    people = [x, k * x, k * x + g]
    text = f"A father is {k} times as old as his son, and the mother is {g} years older than the father. "
    who, ask = (x, "the son") if lv == 2 else (k * x + g, "the mother")
    if lv >= 3:
        h = r.randint(20, 30)
        people.append(k * x + h)
        text += f"The paternal grandfather is {h} years older than the father. "
    if lv >= 4:
        j = r.randint(1, 5)
        people.append(k * x + h - j)
        text += f"The grandmother is {j} years younger than the grandfather. "
        who, ask = people[-1], "the grandmother"
    total = sum(p + n for p in people)
    return f"{text}In {n} years the sum of the ages of all {len(people)} will be {total}. How old is {ask} now?", Fraction(who)


def percent(r, lv):
    def make():
        base = r.randrange(40, 801, 20)
        steps = [(r.choice(["raised", "lowered"]), r.choice([5, 10, 15, 20, 25, 30, 40, 50])) for _ in range(lv + 2 if lv < 3 else 2 * lv + 2)]
        price = Fraction(base)
        for how, p in steps:
            price = price * (100 + p) / 100 if how == "raised" else price * (100 - p) / 100
        story = ", then ".join(f"{how} by {p}%" for how, p in steps)
        if lv < 3:
            if price.denominator != 1:
                return None
            return f"A jacket costs ${base}. Its price is {story}. What is the final price in dollars?", price
        frac = price - (price.numerator // price.denominator)
        if abs(frac - Fraction(1, 2)) < Fraction(1, 20) or price <= 0:
            return None
        rounded = Fraction(int(price + Fraction(1, 2)) if price >= 0 else 0)
        return f"A jacket costs ${base}. Its price is {story}. What is the final price in dollars, rounded to the nearest dollar?", rounded
    return _retry(make)


def ratio(r, lv):
    def make():
        parts = [r.randint(1, 9) for _ in range(2 if lv == 1 else 3 if lv == 2 else 5 if lv == 3 else 6)]
        if len(set(parts)) < len(parts):
            return None
        total = r.randint(2, 30) * sum(parts) * (2 if lv >= 3 else 1) * (3 if lv >= 4 else 1)
        shares = [total * p // sum(parts) for p in parts]
        names = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay"][:len(parts)]
        text = f"${total} is split among {', '.join(names)} in the ratio {':'.join(map(str, parts))}. "
        if lv < 4:
            return text + "How many dollars more does the person with the largest share get than the person with the smallest share?", Fraction(max(shares) - min(shares))
        f = r.choice([Fraction(1, 5), Fraction(1, 4), Fraction(1, 10), Fraction(1, 2)])
        moved = max(shares) * f
        if moved.denominator != 1:
            return None
        return text + f"Then the person with the largest share gives {f.numerator}/{f.denominator} of that share to the person with the smallest share. How many dollars does that smallest-share person have now?", min(shares) + moved
    return _retry(make)


def recurrence(r, lv):
    s, m, c = r.randint(1, 6), r.randint(2, 3), r.randint(-4, 6)
    if lv >= 3:
        p = r.choice([97, 101, 103, 107])
        if lv == 3:
            a = s
            for _ in range(23):
                a = (m * a + c) % p
            return f"A sequence starts with a_1 = {s} and every next term is a_(n+1) = ({m} * a_n + {c % p}) mod {p}. What is a_24?", Fraction(a)
        t = r.randint(2, 9)
        x, y = s, t
        for _ in range(22):
            x, y = y, (x * y + c) % p
        return f"A sequence starts with a_1 = {s} and a_2 = {t}, and then a_(n+2) = (a_n * a_(n+1) + {c % p}) mod {p}. What is a_24?", Fraction(y)
    k = {1: 4, 2: 6}[lv]
    a = s
    for _ in range(k - 1):
        a = m * a + c
    sign = f"+ {c}" if c >= 0 else f"- {-c}"
    return f"A sequence starts with a_1 = {s} and every next term is a_(n+1) = {m} * a_n {sign}. What is a_{k}?", Fraction(a)


def reverse(r, lv):
    def make():
        fr = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 4), Fraction(1, 5), Fraction(2, 3), Fraction(3, 4), Fraction(1, 6)]
        spent = [r.choice(fr) for _ in range(lv + 2 if lv < 3 else 3 * lv)]
        amount = Fraction(r.randint(5, 40))
        for f in reversed(spent):
            amount = amount / (1 - f)
            if amount.denominator != 1:
                return None
        left = amount
        for f in spent:
            left -= left * f
        things = ["a book", "lunch", "a ticket", "a hat", "a game", "a snack", "a scarf", "a toy", "a pen", "a cap", "a kite", "a mug", "a lamp", "a plant"]
        parts = [f"{f.numerator}/{f.denominator} of {'his money' if i == 0 else 'what was left'} on {things[i]}" for i, f in enumerate(spent)]
        return f"Sam spent {', then '.join(parts)}. After that he had ${left} left. How many dollars did he have at the start?", amount
    return _retry(make)


def counting(r, lv):
    n = {1: 100, 2: 400, 3: 20000, 4: 3000}[lv]
    a, b, c = r.sample(range(2, 14), 3)
    if lv <= 2:
        cnt = sum(1 for i in range(1, n + 1) if i % a == 0 or i % b == 0)
        return f"How many integers from 1 to {n} inclusive are divisible by {a} or by {b} (or both)?", Fraction(cnt)
    if lv == 3:
        cnt = sum(1 for i in range(1, n + 1) if (i % a == 0 or i % b == 0) and i % c != 0)
        return f"How many integers from 1 to {n} inclusive are divisible by {a} or by {b} (or both) but not divisible by {c}?", Fraction(cnt)
    k = r.choice([7, 11, 13])
    cnt = sum(1 for i in range(1, n + 1) if sum(map(int, str(i))) % k == 0)
    return f"How many integers from 1 to {n} inclusive have a digit sum that is divisible by {k}?", Fraction(cnt)


def bigmul(r, lv):
    if lv <= 2:
        a, b, c = r.randint(101, 999), r.randint(11, 99) if lv == 1 else r.randint(101, 999), r.randint(10, 999)
        return f"Compute {a} * {b} + {c}.", Fraction(a * b + c)
    if lv == 3:
        a, b, c, d = r.randint(10001, 99999), r.randint(1001, 9999), r.randint(1001, 9999), r.randint(101, 999)
    else:
        a, b, c, d = r.randint(100001, 999999), r.randint(10001, 99999), r.randint(10001, 99999), r.randint(10001, 99999)
    return f"Compute {a} * {b} - {c} * {d}.", Fraction(a * b - c * d)


TEMPLATES = [shop, work, trains, ages, percent, ratio, recurrence, reverse, counting, bigmul]


def build(seed):
    tasks = []
    for fn in TEMPLATES:
        for lv in (1, 2, 3, 4):
            text, ans = fn(random.Random(f"{seed}:arith:{fn.__name__}:{lv}"), lv)
            assert ans.denominator == 1
            tasks.append(dict(id=f"arith-{fn.__name__}-{lv}", cat="arith", level=lv, messages=[{"role": "user", "content": f"{text}\n\n{FORMAT}"}],
                              request={}, grader=dict(kind="number", answer=int(ans))))
    return tasks
