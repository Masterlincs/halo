"""60-item general capability check (15 instructions, 15 maths, 15 knowledge, 15 tool use). Our own questions, automatic grading, T=0.
Purpose: show the adapter did not damage the model outside Minecraft. python3 runs/general/check.py <base_url> <model> <out.jsonl> [effort]"""
import concurrent.futures as cf, json, os, re, sys
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
W = lambda t: re.findall(r"[A-Za-z']+", t)
def js(t):
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S); t = m.group(1) if m else t
    a, b = t.find("{"), t.rfind("}"); return json.loads(t[a:b + 1])
def safe(f):
    def g(t):
        try: return bool(f(t))
        except Exception: return False
    return g
lines = lambda t: [l for l in t.strip().splitlines() if l.strip()]
INSTR = [
 ("Write exactly three bullet points about the benefits of sleep. Start each with '- ' and write nothing else.", lambda t: len(lines(t)) == 3 and all(l.startswith("- ") for l in lines(t))),
 ("Describe a thunderstorm in one sentence without using the letter 'z' and ending with an exclamation mark.", lambda t: t.strip().endswith("!") and "z" not in t.lower() and len(W(t)) > 4),
 ("Reply with only the word BLUE in capital letters.", lambda t: t.strip().strip(".") == "BLUE"),
 ("List five fruits in alphabetical order, one per line, all lowercase, with no numbering.", lambda t: len(lines(t)) == 5 and [l.strip() for l in lines(t)] == sorted(l.strip() for l in lines(t)) and t == t.lower() and not re.search(r"\d", t)),
 ("Give a JSON object with the keys \"city\" and \"country\" for the Eiffel Tower. Output only the JSON.", lambda t: js(t)["city"] == "Paris" and js(t)["country"] == "France" and set(js(t)) == {"city", "country"}),
 ("Write a two-paragraph note thanking a neighbour for watering plants. Separate the paragraphs with a single blank line and use no headings.", lambda t: len([p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]) == 2 and "#" not in t),
 ("Translate 'good morning' into French, Spanish and German. Answer in the form 'French: ...; Spanish: ...; German: ...' on one line.", lambda t: len(lines(t)) == 1 and "bonjour" in t.lower() and "buenos d" in t.lower() and "guten morgen" in t.lower() and t.count(";") >= 2),
 ("Explain what a library is in at most 15 words.", lambda t: 3 <= len(W(t)) <= 15),
 ("Write a sentence about cats that contains the word 'umbrella' and the word 'Tuesday'.", lambda t: "umbrella" in t.lower() and "Tuesday" in t and "cat" in t.lower()),
 ("Answer in capital letters only: what is the capital of Italy?", lambda t: "ROME" in t and t == t.upper()),
 ("Write the numbers from 1 to 10 separated by commas with no spaces, and nothing else.", lambda t: t.strip() == "1,2,3,4,5,6,7,8,9,10"),
 ("Make a markdown table with the columns Animal and Legs and exactly three rows of animals.", lambda t: len([l for l in lines(t) if l.strip().startswith("|")]) == 5 and "Animal" in t and "Legs" in t),
 ("Rewrite this politely in one sentence and start with 'Could you': 'Send me the report now.'", lambda t: t.strip().strip("\"'").startswith("Could you") and "report" in t.lower()),
 ("Sort these words by length, shortest first, comma separated: elephant, cat, horse, ox. Give only the list.", lambda t: [w.strip(" .").lower() for w in t.split(",")] == ["ox", "cat", "horse", "elephant"]),
 ("Finish your reply with the exact line 'END OF MESSAGE'. Before it, name two planets.", lambda t: lines(t)[-1].strip() == "END OF MESSAGE" and sum(p in t for p in "Mercury Venus Earth Mars Jupiter Saturn Uranus Neptune".split()) >= 2)]
MATHS = [("What is 17 * 23?", 391), ("What is 1000 - 387?", 613), ("A shirt costs £40 and is reduced by 15%. What is the new price in pounds?", 34), ("Solve for x: 3x + 7 = 31.", 8),
 ("A train travels 180 km in 2.5 hours. What is its average speed in km/h?", 72), ("What is the sum of the integers from 1 to 50?", 1275), ("What is the greatest common divisor of 84 and 126?", 42),
 ("A rectangle has perimeter 36 and length 11. What is its area?", 77), ("How many ways can 3 books be chosen from 8 different books?", 56), ("What is 2 to the power of 11?", 2048),
 ("Tom has 3 times as many marbles as Ann. Together they have 48. How many does Tom have?", 36), ("What is the remainder when 2026 is divided by 7?", 2026 % 7),
 ("Two fair dice are rolled. What is the probability that the sum is 7? Give a fraction in lowest terms.", Fraction(1, 6)), ("A right triangle has legs 9 and 12. How long is the hypotenuse?", 15),
 ("A tank fills at 12 litres a minute and leaks 3 litres a minute. How many minutes to fill 135 litres from empty?", 15)]
def num(ans):
    def g(t):
        m = re.findall(r"ANSWER:\s*[^\d\-]*(-?[\d,]+(?:\.\d+)?(?:\s*/\s*\d+)?)", t.replace("*", "").replace("$", ""))
        return m and Fraction(m[-1].replace(",", "").replace(" ", "")) == Fraction(ans)
    return g
KNOW = [("What is the chemical symbol for gold?", ["Iron Fe", "Au", "Ag", "Gd"], "B"), ("Which planet has the most mass in the Solar System?", ["Saturn", "Earth", "Neptune", "Jupiter"], "D"), ("Who wrote 'Pride and Prejudice'?", ["Jane Austen", "Charlotte Bronte", "George Eliot", "Mary Shelley"], "A"),
 ("In which year did the Berlin Wall fall?", ["1985", "1987", "1989", "1991"], "C"), ("Which organ produces insulin?", ["Liver", "Pancreas", "Kidney", "Spleen"], "B"), ("What is the capital of Australia?", ["Sydney", "Melbourne", "Perth", "Canberra"], "D"),
 ("Which gas do plants take in for photosynthesis?", ["Carbon dioxide", "Oxygen", "Nitrogen", "Helium"], "A"), ("What is the time complexity of binary search on a sorted array?", ["O(n)", "O(n log n)", "O(log n)", "O(1)"], "C"), ("Which ocean is the deepest?", ["Atlantic", "Pacific", "Indian", "Arctic"], "B"),
 ("Who developed the theory of general relativity?", ["Isaac Newton", "Niels Bohr", "Marie Curie", "Albert Einstein"], "D"), ("What is the SI unit of electrical resistance?", ["Ohm", "Volt", "Ampere", "Watt"], "A"), ("Which country hosted the 2016 Summer Olympics?", ["China", "United Kingdom", "Brazil", "Japan"], "C"),
 ("Which blood cells mainly carry oxygen?", ["White blood cells", "Red blood cells", "Platelets", "Plasma cells"], "B"), ("Which language has the most native speakers?", ["English", "Hindi", "Spanish", "Mandarin Chinese"], "D"), ("What is the main component of the Sun?", ["Hydrogen", "Helium", "Oxygen", "Iron"], "A")]
KNOW[0] = (KNOW[0][0], ["Fe", "Au", "Ag", "Gd"], "B")
TOOLS = """You can call these tools:
get_weather(city: string, unit: "celsius"|"fahrenheit")
send_email(to: string, subject: string, body: string)
search_flights(origin: string, destination: string, date: "YYYY-MM-DD", max_price: number, optional)
set_timer(minutes: number, label: string, optional)
calculator(expression: string)
Reply with exactly one JSON object and nothing else: {"tool": <name>, "arguments": {...}}. Leave out optional arguments the user did not ask for. If no tool fits, reply {"tool": null, "arguments": {}}."""
lo = lambda s: str(s).lower()
def tool(name, f): return lambda t: js(t)["tool"] == name and f(js(t)["arguments"])
USE = [("What's the weather in Oslo in celsius?", "get_weather", lambda a: lo(a["city"]).startswith("oslo") and a["unit"] == "celsius"), ("Weather for Miami please, I use fahrenheit.", "get_weather", lambda a: "miami" in lo(a["city"]) and a["unit"] == "fahrenheit"),
 ("Set a timer for 12 minutes.", "set_timer", lambda a: float(a["minutes"]) == 12 and "label" not in a), ("Remind me when the pasta is done, 9 minutes, label it pasta.", "set_timer", lambda a: float(a["minutes"]) == 9 and lo(a["label"]) == "pasta"),
 ("Set a timer for an hour and a half.", "set_timer", lambda a: float(a["minutes"]) == 90), ("Find flights from London to Rome on 3 March 2027.", "search_flights", lambda a: "london" in lo(a["origin"]) and "rome" in lo(a["destination"]) and a["date"] == "2027-03-03" and "max_price" not in a),
 ("Flights Paris to Tokyo on 2027-05-20 under 900.", "search_flights", lambda a: "paris" in lo(a["origin"]) and "tokyo" in lo(a["destination"]) and a["date"] == "2027-05-20" and float(a["max_price"]) == 900),
 ("I need to fly to Berlin from Madrid on December 24, 2026.", "search_flights", lambda a: "madrid" in lo(a["origin"]) and "berlin" in lo(a["destination"]) and a["date"] == "2026-12-24"), ("Use the calculator for 348 times 27.", "calculator", lambda a: eval(re.sub(r"[^\d+*/(). -]", "", a["expression"].replace("×", "*"))) == 9396),
 ("Calculate (15 + 9) / 4 with the tool.", "calculator", lambda a: eval(re.sub(r"[^\d+*/(). -]", "", a["expression"])) == 6), ("Email sam@example.com with the subject 'Lunch' and the body 'See you at noon'.", "send_email", lambda a: a["to"] == "sam@example.com" and a["subject"] == "Lunch" and a["body"].strip(".") == "See you at noon"),
 ("Tell ana@example.org by email that the meeting moved to 3pm. Subject: Meeting moved.", "send_email", lambda a: a["to"] == "ana@example.org" and lo(a["subject"]).startswith("meeting moved") and "3" in a["body"]), ("Write me a poem about rivers.", None, lambda a: a == {}),
 ("Book me a table at an Italian restaurant.", None, lambda a: a == {}), ("Is it cold in Reykjavik right now? Celsius please.", "get_weather", lambda a: "reykjav" in lo(a["city"]) and a["unit"] == "celsius")]
def final(raw):
    """Inkling puts its thinking in the reply; the answer starts at the last <|content_text|> marker (special tokens are kept in the request)."""
    t = raw.rsplit("<|content_text|>", 1)[-1] if "<|content_text|>" in raw else ("" if "<|content_thinking|>" in raw else raw)
    return re.split(r"<\|[a-z_]+\|>", t)[0].strip()
def items():
    I = [("instructions", None, q, safe(f)) for q, f in INSTR]
    I += [("maths", None, q + " End your reply with a line 'ANSWER: <number>'.", safe(num(a))) for q, a in MATHS]
    I += [("knowledge", None, q + "\n" + "\n".join(f"{c}. {o}" for c, o in zip("ABCD", os_)) + "\nReply with the letter only.", safe(lambda t, a=a: re.match(r"\W*([A-D])\b", t.strip()).group(1) == a)) for q, os_, a in KNOW]
    I += [("tools", TOOLS, q, safe(tool(n, f))) for q, n, f in USE]; return I
if __name__ == "__main__":
    I = items(); assert len(I) == 60
    if sys.argv[1] == "selftest": print({b: sum(x[0] == b for x in I) for b in ("instructions", "maths", "knowledge", "tools")}, "maths ok", all(safe(num(a))(f"so\nANSWER: {a}") for _, a in MATHS)); raise SystemExit
    import eval as ev; ev.EXTRA_BODY = {"skip_special_tokens": False}
    url, model, out = sys.argv[1:4]; eff = sys.argv[4] if len(sys.argv) > 4 else "minimal"; K = os.environ["OPENAI_API_KEY"]
    def one(k):
        b, s, q, f = I[k]
        try: t, u = ev.chat(url, model, K, ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": q}], 6000, 0.0, seed=0, reasoning_effort=eff)
        except Exception as e: return {"i": k, "bucket": b, "q": q, "reply": None, "ok": 0, "err": repr(e)[:200]}
        ans = final(t or ""); return {"i": k, "bucket": b, "q": q, "raw": t, "reply": ans, "ok": int(f(ans)), "tokens": u.get("completion_tokens")}
    with cf.ThreadPoolExecutor(12) as ex: R = list(ex.map(one, range(60)))
    open(out, "w").write("\n".join(json.dumps(r) for r in R) + "\n")
    print(model, "overall", sum(r["ok"] for r in R) / 60, {b: sum(r["ok"] for r in R if r["bucket"] == b) for b in ("instructions", "maths", "knowledge", "tools")}, "errors", sum("err" in r for r in R))
