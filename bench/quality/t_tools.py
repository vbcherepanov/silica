# Category "tools": the reply must be tool call(s) with the right names and exactly the right arguments.
# Levels: 1 literal values, 2 values needing a conversion (units, names -> codes, relative dates), 3 harder phrasing and more arguments,
# 4 two independent requests in one message (parallel calls).
import datetime as dt
import random

TODAY = dt.date(2026, 3, 14)
SYSTEM = (f"You are a helpful assistant with access to tools. Today's date is {TODAY.isoformat()} ({TODAY.strftime('%A')}). "
          "Call the appropriate tool(s) to fulfil the user's request. Only pass optional arguments the user asked for.")


def tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": required}}}


S = lambda d: {"type": "string", "description": d}
I = lambda d: {"type": "integer", "description": d}
TOOLS = {t["function"]["name"]: t for t in [
    tool("get_weather", "Get the current weather for a city.", {"city": S("City name"), "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit; omit unless the user names one"}}, ["city"]),
    tool("get_forecast", "Get a multi-day weather forecast for a city.", {"city": S("City name"), "days": I("Number of days, 1 to 14")}, ["city", "days"]),
    tool("send_email", "Send an email.", {"to": S("Recipient email address"), "subject": S("Subject line"), "body": S("Message body"), "cc": S("CC address; omit if none")}, ["to", "subject", "body"]),
    tool("send_message", "Send a short chat message to a contact.", {"recipient": S("Contact name"), "text": S("Message text")}, ["recipient", "text"]),
    tool("create_event", "Add an event to the calendar.", {"title": S("Event title"), "date": S("Date, YYYY-MM-DD"), "time": S("Start time, 24-hour HH:MM"), "duration_minutes": I("Length in minutes")}, ["title", "date", "time", "duration_minutes"]),
    tool("create_reminder", "Create a reminder that fires at a given date and time.", {"text": S("Reminder text"), "datetime": S("ISO 8601 date-time")}, ["text", "datetime"]),
    tool("set_timer", "Start a countdown timer.", {"seconds": I("Duration in seconds")}, ["seconds"]),
    tool("set_alarm", "Set a daily alarm clock.", {"time": S("Time of day, 24-hour HH:MM")}, ["time"]),
    tool("convert_currency", "Convert an amount of money between currencies.", {"amount": {"type": "number", "description": "Amount to convert"}, "from_currency": S("ISO 4217 code"), "to_currency": S("ISO 4217 code")}, ["amount", "from_currency", "to_currency"]),
    tool("search_web", "Search the web.", {"query": S("Search query"), "max_results": I("Number of results; omit unless the user asks for a number")}, ["query"]),
    tool("book_flight", "Book a flight.", {"origin": S("3-letter IATA airport code"), "destination": S("3-letter IATA airport code"), "date": S("Departure date, YYYY-MM-DD"), "passengers": I("Number of passengers"), "cabin": {"type": "string", "enum": ["economy", "business", "first"], "description": "Cabin class; omit unless the user names one"}}, ["origin", "destination", "date", "passengers"]),
    tool("get_stock_price", "Get the latest stock price.", {"ticker": S("Ticker symbol")}, ["ticker"]),
    tool("translate_text", "Translate text into another language.", {"text": S("Text to translate"), "target_language": {"type": "string", "enum": ["es", "fr", "de", "it", "pt", "ja"], "description": "Target language code"}}, ["text", "target_language"]),
    tool("play_song", "Play a song.", {"title": S("Song title"), "artist": S("Artist name")}, ["title", "artist"]),
    tool("create_file", "Create a text file.", {"path": S("File path"), "content": S("File content")}, ["path", "content"]),
    tool("calculate", "Evaluate an arithmetic expression.", {"expression": S("The expression, using + - * / and parentheses")}, ["expression"]),
    tool("lookup_contact", "Look up a contact's details by name.", {"name": S("Full contact name")}, ["name"]),
    tool("set_thermostat", "Set the target temperature of a room.", {"room": {"type": "string", "enum": ["living_room", "bedroom", "kitchen", "office"]}, "temperature": I("Target temperature"), "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["room", "temperature", "unit"]),
    tool("add_todo", "Add an item to the to-do list.", {"task": S("Task description"), "priority": {"type": "string", "enum": ["low", "medium", "high"]}, "due_date": S("Due date YYYY-MM-DD; omit if none")}, ["task", "priority"]),
    tool("get_distance", "Get the travel distance between two places.", {"origin": S("Start place"), "destination": S("End place"), "mode": {"type": "string", "enum": ["driving", "walking", "cycling"]}}, ["origin", "destination", "mode"]),
]}

CITIES = ["Oslo", "Lisbon", "Nairobi", "Osaka", "Denver", "Lima", "Tallinn", "Hanoi", "Cork", "Perth"]
IATA = {"Berlin": "BER", "Madrid": "MAD", "Rome": "FCO", "Lisbon": "LIS", "Vienna": "VIE", "Dublin": "DUB", "Oslo": "OSL", "Helsinki": "HEL", "Prague": "PRG", "Athens": "ATH"}
PEOPLE = ["Maria Lopez", "Tobias Klein", "Aiko Tanaka", "Samuel Okafor", "Elin Berg", "Rahul Mehta"]
CURRENCIES = {"US dollars": "USD", "euros": "EUR", "Swiss francs": "CHF", "Japanese yen": "JPY", "British pounds": "GBP", "Canadian dollars": "CAD"}
TICKERS = {"Apple": "AAPL", "Microsoft": "MSFT", "Tesla": "TSLA", "Nvidia": "NVDA", "Amazon": "AMZN"}
SONGS = [("Glass Harbour", "The Velvet Owls"), ("Night Ferry", "Mira Soln"), ("Paper Moons", "Quiet Engines"), ("Slow Orbit", "Hanna Vey")]
LANGS = {"Spanish": "es", "French": "fr", "German": "de", "Italian": "it", "Portuguese": "pt", "Japanese": "ja"}
PHRASES = ["good morning", "where is the station", "thank you very much", "the meeting starts at noon", "I would like a coffee"]


def _future(r, lo=2, hi=12):
    d = TODAY + dt.timedelta(days=r.randint(lo, hi))
    return d


def weather(r, lv):
    c = r.choice(CITIES)
    if lv == 1:
        return f"What's the weather in {c} right now?", [("get_weather", {"city": c})]
    u = r.choice(["celsius", "fahrenheit"])
    word = "Celsius" if u == "celsius" else "Fahrenheit"
    return f"I'm heading to {c} soon. How warm is it there at the moment? Please give it in {word}.", [("get_weather", {"city": c, "unit": u})]


def forecast(r, lv):
    c = r.choice(CITIES)
    if lv == 1:
        d = r.randint(2, 6)
        return f"Give me the {d}-day forecast for {c}.", [("get_forecast", {"city": c, "days": d})]
    if lv == 2:
        return f"What will the weather be like in {c} over the next week?", [("get_forecast", {"city": c, "days": 7})]
    return f"Planning a trip to {c} for the next two weeks. What does the forecast look like?", [("get_forecast", {"city": c, "days": 14})]


def email(r, lv):
    p = r.choice(PEOPLE)
    addr = p.split()[0].lower() + "@example.com"
    subj, body = r.choice([("Invoice 4471", "Please find the invoice attached."), ("Lunch Friday", "Are you free for lunch on Friday?"), ("Server maintenance", "The servers will be down tonight at 22:00.")])
    if lv == 1:
        return f'Send an email to {addr} with the subject "{subj}" and the body "{body}".', [("send_email", {"to": addr, "subject": subj, "body": body})]
    if lv == 2:
        return f'Email {p.split()[0]} at {addr}: subject is "{subj}", and write "{body}" in the body.', [("send_email", {"to": addr, "subject": subj, "body": body})]
    cc = "boss@example.com"
    return f'Write to {addr} about "{subj}" saying "{body}" and copy {cc} on it.', [("send_email", {"to": addr, "subject": subj, "body": body, "cc": cc})]


def message(r, lv):
    p = r.choice(PEOPLE)
    t = r.choice(["Running ten minutes late", "Call me when you land", "Happy birthday!"])
    if lv == 1:
        return f'Send a chat message to {p} saying "{t}".', [("send_message", {"recipient": p, "text": t})]
    return f'Text {p}: "{t}"', [("send_message", {"recipient": p, "text": t})]


def event(r, lv):
    title = r.choice(["Dentist", "Team sync", "Piano lesson", "Budget review"])
    if lv == 1:
        d = _future(r)
        h, m, dur = r.randint(8, 18), r.choice([0, 15, 30, 45]), r.choice([30, 45, 60, 90])
        return (f'Add "{title}" to my calendar on {d.isoformat()} at {h:02d}:{m:02d} for {dur} minutes.',
                [("create_event", {"title": title, "date": d.isoformat(), "time": f"{h:02d}:{m:02d}", "duration_minutes": dur})])
    if lv == 2:
        d = TODAY + dt.timedelta(days=1)
        h, m, dur = r.randint(1, 11), r.choice([0, 15, 30, 45]), r.choice([60, 90, 120])
        return (f'Schedule "{title}" for tomorrow at {h}:{m:02d} pm, lasting {dur // 60 if dur % 60 == 0 else dur} {"hours" if dur % 60 == 0 else "minutes"}.',
                [("create_event", {"title": title, "date": d.isoformat(), "time": f"{h + 12:02d}:{m:02d}", "duration_minutes": dur})])
    wd = r.randrange(7)
    d = TODAY + dt.timedelta(days=(wd - TODAY.weekday()) % 7 or 7)
    return (f'Put "{title}" in my calendar for this coming {d.strftime("%A")} at noon, for an hour and a half.',
            [("create_event", {"title": title, "date": d.isoformat(), "time": "12:00", "duration_minutes": 90})])


def timer(r, lv):
    if lv == 1:
        s = r.choice([45, 90, 120, 300])
        return f"Set a timer for {s} seconds.", [("set_timer", {"seconds": s})]
    if lv == 2:
        m = r.randint(2, 45)
        return f"Start a {m} minute timer.", [("set_timer", {"seconds": m * 60})]
    m, s = r.randint(1, 20), r.choice([15, 30, 45])
    if r.random() < 0.5:
        return f"Time my tea: {m} minutes and {s} seconds.", [("set_timer", {"seconds": m * 60 + s})]
    return "Set a timer for an hour and a quarter.", [("set_timer", {"seconds": 4500})]


def alarm(r, lv):
    if lv == 1:
        h, m = r.randint(5, 9), r.choice([0, 15, 30, 45])
        return f"Set an alarm for {h:02d}:{m:02d}.", [("set_alarm", {"time": f"{h:02d}:{m:02d}"})]
    if lv == 2:
        h = r.randint(1, 11)
        return f"Wake me at {h} pm.", [("set_alarm", {"time": f"{h + 12:02d}:00"})]
    h = r.randint(4, 8)
    return f"Set my alarm for a quarter to {h} in the morning.", [("set_alarm", {"time": f"{h - 1:02d}:45"})]


def currency(r, lv):
    amount = r.choice([25, 40, 120, 250, 999])
    if lv == 1:
        a, b = r.sample(sorted(set(CURRENCIES.values())), 2)
        return f"Convert {amount} {a} to {b}.", [("convert_currency", {"amount": amount, "from_currency": a, "to_currency": b})]
    (na, ca), (nb, cb) = r.sample(sorted(CURRENCIES.items()), 2)
    return f"How many {nb} is {amount} {na}?", [("convert_currency", {"amount": amount, "from_currency": ca, "to_currency": cb})]


def search(r, lv):
    q = r.choice(["best espresso machine 2026", "how to repot a monstera", "marathon training plan for beginners", "cheap flights to Lisbon in May"])
    if lv < 3:
        return f'Search the web for "{q}".', [("search_web", {"query": q})]
    n = r.choice([3, 5, 10])
    return f'Look up "{q}" online and show me just the top {n} results.', [("search_web", {"query": q, "max_results": n})]


def flight(r, lv):
    a, b = r.sample(sorted(IATA), 2)
    if lv == 1:
        d = _future(r, 10, 60)
        return f"Book a flight from {IATA[a]} to {IATA[b]} on {d.isoformat()} for 1 passenger in economy.", [("book_flight", {"origin": IATA[a], "destination": IATA[b], "date": d.isoformat(), "passengers": 1, "cabin": "economy"})]
    n = r.choice([2, 3, 4])
    word = {2: "two", 3: "three", 4: "four"}[n]
    if lv == 2:
        d = _future(r, 10, 60)
        return f"I need {word} seats from {a} to {b} on {d.isoformat()}, business class please.", [("book_flight", {"origin": IATA[a], "destination": IATA[b], "date": d.isoformat(), "passengers": n, "cabin": "business"})]
    d = TODAY + dt.timedelta(days=(4 - TODAY.weekday()) % 7 or 7)
    return f"Book {word} of us on this coming Friday from {a} to {b}.", [("book_flight", {"origin": IATA[a], "destination": IATA[b], "date": d.isoformat(), "passengers": n})]


def stock(r, lv):
    name, t = r.choice(sorted(TICKERS.items()))
    if lv == 1:
        return f"Get the stock price for {t}.", [("get_stock_price", {"ticker": t})]
    return f"How is {name} stock trading right now?", [("get_stock_price", {"ticker": t})]


def translate(r, lv):
    name, code = r.choice(sorted(LANGS.items()))
    p = r.choice(PHRASES)
    if lv == 1:
        return f'Translate "{p}" into {name}.', [("translate_text", {"text": p, "target_language": code})]
    return f'How do you say "{p}" in {name}?', [("translate_text", {"text": p, "target_language": code})]


def song(r, lv):
    t, a = r.choice(SONGS)
    if lv == 1:
        return f'Play "{t}" by {a}.', [("play_song", {"title": t, "artist": a})]
    return f'Put on {a}\'s song "{t}".', [("play_song", {"title": t, "artist": a})]


def file(r, lv):
    path = r.choice(["notes/todo.txt", "hello.py", "reports/q3.md"])
    content = r.choice(["buy milk", "print('hi')", "# Q3 summary"])
    if lv == 1:
        return f'Create a file at {path} containing exactly: {content}', [("create_file", {"path": path, "content": content})]
    return f'Make a new file called {path} and put this in it: {content}', [("create_file", {"path": path, "content": content})]


def calculate(r, lv):
    a, b, c, d = (r.randint(2, 40) for _ in range(4))
    if lv == 1:
        return f"Calculate {a} * {b}.", [("calculate", {"expression": f"{a} * {b}"})]
    if lv == 2:
        return f"What is ({a} + {b}) * {c}?", [("calculate", {"expression": f"({a} + {b}) * {c}"})]
    return f"Work out {a} * ({b} - {c}) / {d} for me.", [("calculate", {"expression": f"{a} * ({b} - {c}) / {d}"})]


def contact(r, lv):
    p = r.choice(PEOPLE)
    if lv == 1:
        return f'Find the contact "{p}".', [("lookup_contact", {"name": p})]
    return f"What is {p}'s phone number?", [("lookup_contact", {"name": p})]


def thermostat(r, lv):
    room = r.choice(["living_room", "bedroom", "kitchen", "office"])
    label = room.replace("_", " ")
    if lv == 1:
        t = r.randint(17, 24)
        return f"Set the {label} thermostat to {t} degrees Celsius.", [("set_thermostat", {"room": room, "temperature": t, "unit": "celsius"})]
    t = r.randint(66, 76)
    return f"It is chilly in the {label}. Make it {t} degrees Fahrenheit.", [("set_thermostat", {"room": room, "temperature": t, "unit": "fahrenheit"})]


def todo(r, lv):
    task = r.choice(["renew passport", "water the plants", "send tax forms", "book dentist"])
    if lv == 1:
        pr = r.choice(["low", "medium", "high"])
        return f'Add "{task}" to my to-do list with {pr} priority.', [("add_todo", {"task": task, "priority": pr})]
    if lv == 2:
        word, pr = r.choice([("It is urgent", "high"), ("There is no rush", "low")])
        return f'Add "{task}" to my to-do list. {word}.', [("add_todo", {"task": task, "priority": pr})]
    d = TODAY + dt.timedelta(days=(4 - TODAY.weekday()) % 7 + 7)
    return f'Remind me via the to-do list: "{task}", medium priority, due the Friday after this coming one.', [("add_todo", {"task": task, "priority": "medium", "due_date": d.isoformat()})]


def distance(r, lv):
    a, b = r.sample(["Hamburg", "Leipzig", "Bremen", "Dresden", "Cologne"], 2)
    if lv == 1:
        m = r.choice(["driving", "walking", "cycling"])
        return f"How far is it from {a} to {b} by {m}?", [("get_distance", {"origin": a, "destination": b, "mode": m})]
    word, m = r.choice([("on foot", "walking"), ("by bike", "cycling"), ("by car", "driving")])
    return f"I want to get from {a} to {b} {word}. What is the distance?", [("get_distance", {"origin": a, "destination": b, "mode": m})]


SCENARIOS = [weather, forecast, email, message, event, timer, alarm, currency, search, flight, stock, translate, song, file, calculate, contact, thermostat, todo, distance]
DISTRACTORS = {1: 4, 2: 6, 3: 9, 4: 7}
PLAN = [(1, 8), (2, 12), (3, 12), (4, 8)]


def _tools_for(r, calls, level):
    names = {c[0] for c in calls}
    pool = [n for n in sorted(TOOLS) if n not in names]
    chosen = sorted(names) + r.sample(pool, DISTRACTORS[level])
    r.shuffle(chosen)
    return [TOOLS[n] for n in chosen]


def build(seed):
    tasks, idx = [], 0
    for level, count in PLAN:
        r = random.Random(f"{seed}:tools:{level}")
        order = r.sample(SCENARIOS, len(SCENARIOS))
        for k in range(count):
            if level < 4:
                text, calls = order[k](r, level)
            else:
                (t1, c1), (t2, c2) = order[2 * k](r, 2), order[2 * k + 1](r, 3)
                text, calls = f"{t1} Also: {t2}", c1 + c2
            request = dict(tools=_tools_for(r, calls, level))
            tasks.append(dict(id=f"tools-{idx:02d}", cat="tools", level=level,
                              messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], request=request,
                              grader=dict(kind="tools", calls=[dict(name=n, arguments=a) for n, a in calls], squash=["expression"])))
            idx += 1
    return tasks
