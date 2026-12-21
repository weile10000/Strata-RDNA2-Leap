"""R5.14 independent 240-question quality regression suite (6 domains x 40)."""
import random, json

def arith_cases():
    rng = random.Random(514101)
    for j in range(40):
        if j % 2 == 0:
            a, b, c = rng.randint(12, 49), rng.randint(3, 19), rng.randint(10, 99)
            ans = a * b + c
            q = f"Compute {a} * {b} + {c}. Reply with only the integer."
        else:
            a, b, c = rng.randint(25, 95), rng.randint(2, 12), rng.randint(5, 40)
            ans = a * b - c
            q = f"Compute {a} * {b} - {c}. Reply with only the integer."
        yield 'arith', q, str(ans), None

def logic_cases():
    rng = random.Random(514202)
    words = ['alpha', 'bravo', 'cedar', 'delta', 'ember', 'flint', 'grove', 'haven', 'ivory', 'joker', 'knoll', 'lunar']
    for j in range(40):
        kind = j % 4
        if kind == 0:
            arr = rng.sample(range(10, 99), 6)
            k = rng.randint(1, 4)
            ans = arr[::-1][k]
            q = f"Given list {arr}, reverse it and return the element at 0-based index {k}. Reply with only the integer."
        elif kind == 1:
            x = rng.randint(10, 50)
            a, b, c = rng.randint(3, 15), rng.randint(2, 5), rng.randint(1, 20)
            ans = (x + a) * b - c
            q = f"Start with {x}. Add {a}, multiply by {b}, then subtract {c}. Reply with only the final integer."
        elif kind == 2:
            arr = rng.sample(range(1, 60), 7)
            t = rng.randint(15, 45)
            ans = sum(1 for v in arr if v > t)
            q = f"How many numbers in {arr} are strictly greater than {t}? Reply with only the integer."
        else:
            picked = rng.sample(words, 5)
            idx = rng.randint(0, 4)
            ans = picked[idx]
            q = f"Items in order: {', '.join(picked)}. What is item #{idx+1} (1-based)? Reply with only the word."
        yield 'logic', q, str(ans), None

def json_cases():
    rng = random.Random(514303)
    depts = ['core', 'infra', 'ml', 'edge', 'data', 'sec']
    for j in range(40):
        recs = [
            dict(id=f"U{100+k}", dept=rng.choice(depts), score=rng.randint(10, 99), active=rng.choice([True, False]))
            for k in range(5)
        ]
        blob = json.dumps(recs, ensure_ascii=False)
        if j % 2 == 0:
            t = rng.choice(recs)
            q = f"JSON records:\n{blob}\nWhat is the score of {t['id']}? Reply with only the integer."
            ans = str(t['score'])
        else:
            d = rng.choice(depts)
            ans = str(sum(1 for r in recs if r['dept'] == d))
            q = f"JSON records:\n{blob}\nHow many records have dept == \"{d}\"? Reply with only the integer."
        yield 'json', q, ans, None

def long_doc():
    rng = random.Random(514404)
    regions = ['NORTH', 'SOUTH', 'EAST', 'WEST', 'CENTRAL']
    statuses = ['OPEN', 'SHIPPED', 'HOLD', 'CLOSED']
    rows = []
    for i in range(1800):
        rows.append((
            f"ORD-{i:04d}",
            rng.choice(regions),
            rng.randint(2, 45),
            rng.randint(11, 98),
            rng.choice(statuses),
        ))
    lines = ["Order Ledger. Columns: order_id | region | qty | unit_price | status\n"]
    lines.extend(f"{oid} | {reg} | {qty} | {price} | {st}\n" for oid, reg, qty, price, st in rows)
    lines.append("End of Order Ledger.\n")
    return ''.join(lines), rows

def long_cases():
    doc, rows = long_doc()
    rng = random.Random(514505)
    # 40 lookup questions spanning full document (start, middle, end)
    idxs = sorted(rng.sample(range(len(rows)), 40))
    rng.shuffle(idxs)
    for j, i in enumerate(idxs):
        oid, reg, qty, price, st = rows[i]
        if j % 3 == 0:
            q = f"What is the unit_price of {oid}? Reply with only the integer."
            ans = str(price)
        elif j % 3 == 1:
            q = f"What is the qty of {oid}? Reply with only the integer."
            ans = str(qty)
        else:
            q = f"What is the region of {oid}? Reply with only the region name."
            ans = reg
        yield 'long_lookup', doc, q, ans

    # 40 cross-field / cross-row arithmetic questions
    idxs2 = rng.sample(range(len(rows)), 40)
    for j, i in enumerate(idxs2):
        oid, reg, qty, price, st = rows[i]
        i2 = (i + 877) % len(rows)
        oid2, _, qty2, price2, _ = rows[i2]
        if j % 2 == 0:
            q = f"For {oid}, compute qty + unit_price. Reply with only the integer."
            ans = str(qty + price)
        else:
            q = f"Compute qty of {oid} plus qty of {oid2}. Reply with only the integer."
            ans = str(qty + qty2)
        yield 'long_calc', doc, q, ans

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an integer amount from one currency to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "integer"},
                    "from_cur": {"type": "string"},
                    "to_cur": {"type": "string"},
                },
                "required": ["amount", "from_cur", "to_cur"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_orders",
            "description": "Look up an order by ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "include_history": {"type": "boolean"},
                },
                "required": ["order_id", "include_history"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_alert",
            "description": "Create a latency alert for a service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "threshold_ms": {"type": "integer"},
                },
                "required": ["service", "threshold_ms"],
            },
        },
    },
]

def tool_code_cases():
    rng = random.Random(514606)
    cities = ['Tokyo', 'Berlin', 'Austin', 'Seoul', 'Toronto']
    curs = [('USD', 'JPY'), ('EUR', 'USD'), ('GBP', 'CAD'), ('AUD', 'EUR'), ('CHF', 'USD')]
    svcs = ['auth-api', 'billing', 'search-v2', 'ingest', 'router']
    # 20 tool-calling tasks
    for j in range(20):
        kind = j % 4
        if kind == 0:
            city = cities[j // 4]
            unit = 'celsius' if j % 2 == 0 else 'fahrenheit'
            q = f"Call the weather tool for {city} in {unit}."
            exp = dict(name='get_weather', args=dict(city=city, unit=unit))
        elif kind == 1:
            amt = rng.randint(50, 950)
            fc, tc = curs[j // 4]
            q = f"Convert {amt} {fc} to {tc} using the currency tool."
            exp = dict(name='convert_currency', args=dict(amount=amt, from_cur=fc, to_cur=tc))
        elif kind == 2:
            oid = f"ORD-{rng.randint(1000, 9999)}"
            hist = (j % 2 == 0)
            q = f"Search for order {oid} with include_history set to {'true' if hist else 'false'}."
            exp = dict(name='search_orders', args=dict(order_id=oid, include_history=hist))
        else:
            svc = svcs[j // 4]
            ms = rng.choice([120, 250, 400, 750, 1200])
            q = f"Schedule a latency alert for service {svc} with threshold {ms} ms."
            exp = dict(name='schedule_alert', args=dict(service=svc, threshold_ms=ms))
        yield 'tool', q, exp, TOOLS

    # 20 concise Python expression / comprehension tasks
    for j in range(20):
        kind = j % 4
        if kind == 0:
            a, b = rng.randint(2, 9), rng.randint(3, 8)
            ans = len(range(a, a + b * 3, 3))
            q = f"What does Python print? Reply with only the integer.\nprint(len(range({a}, {a + b * 3}, 3)))"
        elif kind == 1:
            s = ''.join(rng.choices('abcdefg', k=7))
            ans = s[1:6:2]
            q = f"What does Python print? Reply with only the string without quotes.\nprint('{s}'[1:6:2])"
        elif kind == 2:
            nums = rng.sample(range(1, 20), 5)
            ans = max(nums) - min(nums)
            q = f"What does Python print? Reply with only the integer.\na={nums}\nprint(max(a)-min(a))"
        else:
            d = {'x': rng.randint(5, 25), 'y': rng.randint(5, 25)}
            ans = d['x'] * 2 + d['y']
            q = f"What does Python print? Reply with only the integer.\nd={d}\nprint(d['x']*2 + d['y'])"
        yield 'code', q, str(ans), None

def all_items():
    items = []
    for k, q, ans, tools in arith_cases():
        items.append(dict(cat=k, doc=None, q=q, ans=ans, tools=tools))
    for k, q, ans, tools in logic_cases():
        items.append(dict(cat=k, doc=None, q=q, ans=ans, tools=tools))
    for k, q, ans, tools in json_cases():
        items.append(dict(cat=k, doc=None, q=q, ans=ans, tools=tools))
    for k, doc, q, ans in long_cases():
        items.append(dict(cat=k, doc=doc, q=q, ans=ans, tools=None))
    for k, q, ans, tools in tool_code_cases():
        items.append(dict(cat=k, doc=None, q=q, ans=ans, tools=tools))
    assert len(items) == 240, len(items)
    return items
