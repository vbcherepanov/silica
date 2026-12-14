# Category "struct": json_schema response_format. The reply must validate against the schema and every field must equal the value
# computed from the generated facts (some fields need conversion or arithmetic).
import datetime as dt
import json
import random
from decimal import Decimal

NAMES = ["Marta Kowalski", "Jonas Berg", "Priya Nair", "Tomas Silva", "Hana Ito", "Liam Walsh", "Ines Duarte", "Oskar Lund", "Nadia Farouk", "Felix Brandt"]
FIRST = [n.split()[0] for n in NAMES]
CITIES = ["Lisbon", "Gdansk", "Osaka", "Bergen", "Porto", "Leeds", "Kyoto", "Tartu", "Graz", "Bilbao"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
FORMAT = "Extract the information from the text below into a JSON object that follows the schema given after the text. Lists keep the order in which items appear in the text."


def obj(props, desc=None):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False, **({"description": desc} if desc else {})}


STR, INT, NUM, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}


def person(r, lv):
    n, c0, c1 = r.sample(NAMES, 1)[0], *r.sample(CITIES, 2)
    age = r.randint(19, 70)
    sib = r.choice([x for x in NAMES if x != n])
    job = r.choice(["architect", "nurse", "welder", "pilot", "teacher"])
    mail = n.split()[0].lower() + "@example.org"
    text = f"{n}, {age}, moved from {c0} to {c1} last spring."
    props, exp = {"name": STR, "age": INT, "city": {"type": "string", "description": "current city"}}, {"name": n, "age": age, "city": c1}
    if lv >= 2:
        text += f" Her brother {sib} ({age - r.randint(2, 9)}) still lives in {c0}."
    if lv >= 3:
        text += f" By trade {n.split()[0]} is a {job}; you can write to {mail}."
        props |= {"occupation": STR, "email": STR}
        exp |= {"occupation": job, "email": mail}
    if lv >= 4:
        props["birth_year"] = {"type": "integer", "description": "year of birth, assuming the current year is 2026"}
        exp["birth_year"] = 2026 - age
    return text, "person", obj(props), exp


def product(r, lv):
    name = r.choice(["Trailmate Backpack", "Aurora Desk Lamp", "Brewline Kettle", "Quietstep Sneakers"])
    cents = r.randint(1500, 49999)
    price = Decimal(cents) / 100
    stock = r.random() < 0.5
    tags = r.sample(["waterproof", "lightweight", "recycled", "compact", "cordless", "vegan"], r.randint(1, 3))
    shown = f"{price:,.2f}"
    text = f"Product: {name}. Price: EUR {shown}. {'Currently in stock.' if stock else 'Currently sold out.'} Tags: {', '.join(tags)}."
    props = {"name": STR, "price": NUM, "in_stock": BOOL, "tags": {"type": "array", "items": STR}}
    exp = {"name": name, "price": float(price), "in_stock": stock, "tags": tags}
    if lv >= 3:
        pct = r.choice([10, 15, 20, 25])
        text += f" This week there is {pct}% off."
        props["sale_price"] = {"type": "number", "description": "price after the discount, rounded to 2 decimals"}
        exp["sale_price"] = float((price * (100 - pct) / 100).quantize(Decimal("0.01")))
    if lv >= 2:
        w = r.randint(2, 24) * 100
        text += f" Weight: {w / 1000:.1f} kg."
        props["weight_g"] = {"type": "integer", "description": "weight in grams"}
        exp["weight_g"] = w
    return text, "product", obj(props), exp


def event(r, lv):
    title = r.choice(["Quarterly planning", "Garden party", "Product demo", "Board dinner"])
    d = dt.date(2026, r.randint(1, 12), r.randint(1, 28))
    h, m = r.randint(1, 9), r.choice([0, 15, 30, 45])
    dur = r.choice([45, 60, 90, 120])
    people = r.sample(FIRST, r.randint(2, 3 + lv))
    end = dt.datetime(2026, 1, 1, h + 12, m) + dt.timedelta(minutes=dur)
    date_text = f"{MONTHS[d.month - 1]} {d.day}, 2026" if lv < 3 else f"{d.day}/{d.month}/2026 (day/month/year)"
    text = f'"{title}" takes place on {date_text}, starting at {h}:{m:02d} pm. Invited: {", ".join(people[:-1])} and {people[-1]}.'
    props = {"title": STR, "date": {"type": "string", "description": "ISO date YYYY-MM-DD"}, "start_time": {"type": "string", "description": "24-hour HH:MM"}, "attendee_count": INT}
    exp = {"title": title, "date": d.isoformat(), "start_time": f"{h + 12:02d}:{m:02d}", "attendee_count": len(people)}
    if lv >= 2:
        text += f" It ends at {end.hour - 12}:{end.minute:02d} pm."
        props["duration_minutes"] = INT
        exp["duration_minutes"] = dur
    if lv >= 4:
        props["attendees"] = {"type": "array", "items": STR}
        exp["attendees"] = people
    return text, "event", obj(props), exp


def invoice(r, lv):
    things = [("USB cable", 3), ("Notebook", 2), ("Desk mat", 18), ("Headset", 45), ("Webcam", 60), ("Monitor stand", 30)]
    rows = r.sample(things, 1 + lv)
    items, lines, cents = [], [], 0
    for d, base in rows:
        q, price = r.randint(1, 5), Decimal(base) + Decimal(r.choice([0, 0.5, 0.99, 0.25]))
        items.append({"description": d, "quantity": q, "unit_price": float(price)})
        lines.append(f"{q} x {d} at {price:.2f} each")
        cents += int(q * price * 100)
    total = Decimal(cents) / 100
    props = {"items": {"type": "array", "items": obj({"description": STR, "quantity": INT, "unit_price": NUM})}, "total": {"type": "number", "description": "sum of quantity * unit_price over all items"}}
    exp = {"items": items, "total": float(total)}
    text = "Order confirmation. " + "; ".join(lines) + "."
    if lv >= 4:
        tax = r.choice([5, 10, 20])
        text += f" A {tax}% sales tax is added to the whole order."
        props["total_with_tax"] = {"type": "number", "description": "total including tax, rounded to 2 decimals"}
        exp["total_with_tax"] = float((total * (100 + tax) / 100).quantize(Decimal("0.01")))
    return text, "invoice", obj(props), exp


def review(r, lv):
    stars = r.randint(1, 5)
    sent = "negative" if stars <= 2 else "neutral" if stars == 3 else "positive"
    price_bad = r.random() < 0.5
    opener = {1: "Terrible, I want my money back.", 2: "Disappointing overall.", 3: "It is fine, nothing special.", 4: "Really good, would buy again.", 5: "Absolutely fantastic!"}[stars]
    text = f"{opener} I rate it {stars} out of 5. " + ("The price felt too high for what you get. " if price_bad else "The price was fair. ")
    props = {"sentiment": {"type": "string", "enum": ["negative", "neutral", "positive"]}, "stars": {"type": "integer", "minimum": 1, "maximum": 5}, "complains_about_price": BOOL}
    exp = {"sentiment": sent, "stars": stars, "complains_about_price": price_bad}
    if lv >= 2:
        late = r.random() < 0.5
        text += "Delivery took three weeks. " if late else "Delivery was quick. "
        props["delivery_was_slow"] = BOOL
        exp["delivery_was_slow"] = late
    if lv >= 3:
        rec = stars >= 4
        text += "My sister asked me whether she should get one, and I told her " + ("to go for it." if rec else "to skip it.")
        props["would_recommend"] = BOOL
        exp["would_recommend"] = rec
    if lv >= 4:
        text += f" Reviewed by {r.choice(NAMES)} on verified purchase."
        props["verified"] = BOOL
        exp["verified"] = True
    return text, "review", obj(props), exp


def address(r, lv):
    rows = [("Königstraße 5", "70173", "Stuttgart", "Germany", "DE"), ("12 Rue Mouffetard", "75005", "Paris", "France", "FR"), ("221 Baker Street", "NW1 6XE", "London", "United Kingdom", "GB"),
            ("Calle Mayor 14", "28013", "Madrid", "Spain", "ES"), ("Via Roma 3", "00184", "Rome", "Italy", "IT"), ("Damrak 70", "1012 LM", "Amsterdam", "the Netherlands", "NL"),
            ("742 Evergreen Terrace", "97403", "Eugene", "United States", "US")]
    street, pc, city, country, code = r.choice(rows)
    text = f"Ship to: {street}, {pc} {city}, {country}." if lv < 3 else f"Please deliver to {country}: {city}, {street} (postal code {pc})."
    props = {"street": STR, "city": STR, "postal_code": STR, "country_code": {"type": "string", "enum": ["DE", "FR", "GB", "ES", "IT", "NL", "US"], "description": "ISO 3166-1 alpha-2"}}
    exp = {"street": street, "city": city, "postal_code": pc, "country_code": code}
    if lv >= 2:
        floor = r.randint(1, 9)
        text += f" Ring the bell on floor {floor}."
        props["floor"] = INT
        exp["floor"] = floor
    if lv >= 4:
        text += " Business hours: 9 to 5, Monday to Friday."
        props["delivery_days"] = {"type": "array", "items": {"type": "string", "enum": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]}}
        exp["delivery_days"] = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    return text, "address", obj(props), exp


def recipe(r, lv):
    ing = [("flour", "g", 200, "grams of"), ("milk", "ml", 250, "millilitres of"), ("sugar", "tbsp", 2, "tablespoons of"), ("salt", "tsp", 1, "teaspoon of"), ("eggs", "piece", 3, ""),
           ("butter", "g", 50, "grams of"), ("vanilla", "tsp", 2, "teaspoons of")]
    chosen = r.sample(ing, 1 + lv)
    rows, parts = [], []
    for name, unit, base, words in chosen:
        amt = base * r.choice([1, 2])
        rows.append({"name": name, "amount": amt, "unit": unit})
        parts.append(f"{amt} {words} {name}".replace("  ", " "))
    prep, cook = r.choice([20, 25, 35, 45]), r.choice([30, 40, 50, 75])
    servings = r.randint(2, 8)
    text = (f"Pancakes for {servings}. You need: {', '.join(parts)}. Preparation takes {prep} minutes and cooking takes "
            + (f"{cook} minutes." if cook < 60 else f"1 hour {cook - 60} minutes." if cook > 60 else "1 hour."))
    props = {"servings": INT, "total_minutes": {"type": "integer", "description": "preparation plus cooking"},
             "ingredients": {"type": "array", "items": obj({"name": STR, "amount": NUM, "unit": {"type": "string", "enum": ["g", "ml", "tbsp", "tsp", "piece"]}})}}
    exp = {"servings": servings, "total_minutes": prep + cook, "ingredients": rows}
    return text, "recipe", obj(props), exp


def actions(r, lv):
    tasks = ["send the budget", "book the venue", "update the roadmap", "review the contract", "order the laptops", "draft the press note"]
    rows = []
    for t in r.sample(tasks, 1 + lv):
        d = dt.date(2026, r.randint(4, 9), r.randint(1, 28))
        rows.append((r.choice(FIRST), t, d))
    text = "Meeting notes. " + " ".join(f'{o} will "{t}" by {MONTHS[d.month - 1]} {d.day}.' for o, t, d in rows)
    item = obj({"owner": STR, "task": STR, "due": {"type": "string", "description": "ISO date YYYY-MM-DD, year 2026"}})
    props = {"action_items": {"type": "array", "items": item}}
    exp = {"action_items": [{"owner": o, "task": t, "due": d.isoformat()} for o, t, d in rows]}
    if lv >= 3:
        props["earliest_due"] = {"type": "string", "description": "earliest due date, ISO"}
        exp["earliest_due"] = min(d for _, _, d in rows).isoformat()
    return text, "action_items", obj(props), exp


def company(r, lv):
    offices = [(c, r.randint(5, 400)) for c in r.sample(CITIES, 1 + lv)]
    name = r.choice(["Northwind Labs", "Bluepeak Systems", "Tidal Robotics"])
    founded = r.randint(1985, 2018)
    text = f"{name} was founded in {founded}. Offices: " + "; ".join(f"{c} ({n} employees)" for c, n in offices) + "."
    props = {"name": STR, "founded": INT, "offices": {"type": "array", "items": obj({"city": STR, "employees": INT})}}
    exp = {"name": name, "founded": founded, "offices": [{"city": c, "employees": n} for c, n in offices]}
    if lv >= 2:
        props["total_employees"] = INT
        exp["total_employees"] = sum(n for _, n in offices)
    if lv >= 3:
        props["largest_office_city"] = STR
        exp["largest_office_city"] = max(offices, key=lambda o: o[1])[0]
    if lv >= 4:
        props["age_in_2026"] = INT
        exp["age_in_2026"] = 2026 - founded
    return text, "company", obj(props), exp


def roster(r, lv):
    pool = NAMES + [f"{f} Vega" for f in ("Noor", "Pavel", "Rosa", "Sven")]
    people = list(zip(r.sample(pool, 3 + 2 * lv), r.sample(range(17, 61), 3 + 2 * lv)))
    text = "Roster: " + ", ".join(f"{n} ({a})" for n, a in people) + "."
    adults = sorted(n for n, a in people if a >= 30)
    props = {"count_30_plus": {"type": "integer", "description": "how many people are aged 30 or older"}, "oldest": STR}
    exp = {"count_30_plus": len(adults), "oldest": max(people, key=lambda p: (p[1], p[0]))[0]}
    if lv >= 2:
        props["names_30_plus_alphabetical"] = {"type": "array", "items": STR, "description": "names of people aged 30 or older, sorted alphabetically"}
        exp["names_30_plus_alphabetical"] = adults
    if lv >= 4:
        props["average_age"] = {"type": "number", "description": "mean age rounded to 1 decimal"}
        exp["average_age"] = round(sum(a for _, a in people) / len(people) + 1e-9, 1)
    return text, "roster", obj(props), exp


TEMPLATES = [person, product, event, invoice, review, address, recipe, actions, company, roster]


def build(seed):
    tasks = []
    for fn in TEMPLATES:
        for lv in (1, 2, 3, 4):
            text, name, schema, exp = fn(random.Random(f"{seed}:struct:{fn.__name__}:{lv}"), lv)
            tasks.append(dict(id=f"struct-{fn.__name__}-{lv}", cat="struct", level=lv, messages=[{"role": "user", "content": f"{FORMAT}\n\nText:\n{text}\n\nSchema:\n{json.dumps(schema, indent=1)}"}],
                              request=dict(response_format={"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}),
                              grader=dict(kind="struct", schema=schema, expected=exp)))
    return tasks
