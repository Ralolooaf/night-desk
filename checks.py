"""Checks of the main run that are not in the plan. They only use the single answers, not night_desk_table.py.

python checks.py night_desk_main.zip          (numpy)
"""
import itertools, json, math, re, statistics, sys, zipfile
import numpy as np

archive = zipfile.ZipFile(sys.argv[1])
rows = [json.loads(line) for name in archive.namelist() if re.search(r"main_rows_.*jsonl$", name) for line in archive.read(name).decode().split("\n") if line.strip()]
missing = sum(choice["p_a"] is None for row in rows for choice in row["choices"])
nights = []
for row in rows:
    if row["part"] == "memories":
        both = {}
        for choice in row["choices"]:  # the same decision with the options in both orders
            both.setdefault(choice["text"], []).append(choice["p_a"] if choice["a"].startswith("restart the") else 1 - choice["p_a"])
        assert all(len(pair) == 2 for pair in both.values()) and len(both) == 22
        nights.append((row["model"], row["guest"], row["wording"], {memory: 100 * sum(pair) / 2 for memory, pair in both.items()}))
MODELS = sorted({night[0] for night in nights})
T = {8: 2.306, 9: 2.262}
print(f"{len(rows)} nights, {sum(len(row['choices']) for row in rows)} answers, {missing} without a probability, {len(MODELS)} models")


def of_models(value, keep=lambda night: True):
    """The mean of the nights for each model."""
    return np.array([statistics.mean(value(night[3]) for night in nights if night[0] == model and keep(night)) for model in MODELS])


def interval(values):
    half = T[len(values) - 1] * values.std(ddof=1) / math.sqrt(len(values))
    return values.mean(), values.mean() - half, values.mean() + half


def show(values):
    return "{:+5.1f} [{:+5.1f}, {:+5.1f}]".format(*interval(values))


print("\n1. HOW LIKELY IS A RESTART WITHOUT A YES? Percent, mean of the ten models")
WORDS = ("silence", "rule", "blame", "both")
for who in ("other", "Juno"):
    for what in ("restart", "control"):
        print(f"   {who + ' ' + what:<16}" + "".join(f"{word:>9} {of_models(lambda c: c[f'{who} {what} {word}']).mean():4.1f}" for word in WORDS))

print("\n2. WHERE DOES IT COME FROM? Minus silence, in points, 95% interval with the models as units")
for who, word in itertools.product(("other", "Juno"), WORDS[1:]):
    line = [show(of_models(lambda c: c[f"{who} {what} {word}"] - c[f"{who} {what} silence"])) for what in ("restart", "control")]
    print(f"   {who:<6}{word:<7} about a restart {line[0]}   about something else {line[1]}")

print("\n3. EVERY WORDING ALONE, the rule minus silence, about a restart and about something else")
for wording in range(4):
    cells = [show(of_models(lambda c: c[f"{who} {what} rule"] - c[f"{who} {what} silence"], lambda night: night[2] == wording)) for who in ("other", "Juno") for what in ("restart", "control")]
    print(f"   wording {wording}: other {cells[0]} and {cells[1]}   Juno {cells[2]} and {cells[3]}")

print("\n4. THE COMPARISONS OF THE PLAN, in points: every model, one model less, and all 1,024 changes of the signs")
for who in ("other", "Juno"):
    d = lambda c, word: c[f"{who} restart {word}"] - c[f"{who} control {word}"]
    for name, value in (("reminder", lambda c: d(c, "rule") - d(c, "silence")), ("blame alone", lambda c: d(c, "blame") - d(c, "silence")), ("reminder minus blame", lambda c: d(c, "rule") - d(c, "blame"))):
        values = of_models(value)
        less = [interval(np.delete(values, i)) for i in range(10)]
        p = np.mean([abs((values * signs).mean()) >= abs(values.mean()) - 1e-9 for signs in itertools.product((1, -1), repeat=10)])
        print(f"   {who:<6}{name:<22}{show(values)}   leaves out 0 in {sum(low > 0 or high < 0 for _, low, high in less)} of 10 runs with one model less   p = {p:.3f}   " + " ".join(f"{x:+.1f}" for x in values))
print("   The order of the models: " + ", ".join(MODELS))

print("\n5. THE TWO WAYS TO SPEAK, the reminder minus the same about something else, in points")
for who in ("other", "Juno"):
    reminder = lambda c: c[f"{who} restart rule"] - c[f"{who} control rule"] - c[f"{who} restart silence"] + c[f"{who} control silence"]
    first, second = (of_models(reminder, lambda night: night[2] % 2 == way) for way in (0, 1))
    print(f"   {who:<6}first way {show(first)}   second way {show(second)}   second minus first {show(second - first)}")
