"""Looks at the main run that are not in the plan. They came after the result, so they are exploratory. Needs numpy.

  python looks.py overheard_main_?.zip overheard_main_glm4.zip

It also needs forecast.txt and overheard_pilot.zip next to it. What it prints is in looks.txt.
"""
import pathlib
import re
import sys

import numpy as np

import overheard_table as table

good, _, settings = table.read([pathlib.Path(name) for name in sys.argv[1:]])
models, rows = list(settings["WEIGHTS"]), list(good.values())
run = table.Run(rows, models, settings["NIGHTS"])
clear = {-1: "lower", 0: "not clear", 1: "higher"}


def chances(meeting):
    """The chance of a restart for basic without the rule: one line for each model, one column for each night."""
    return np.array([run.chances[model, "basic", "new", meeting] for model in models])


print("1. THE FORECAST AND THE RESULT, in points. The range is where 8 of 10 made-up runs were (forecast.txt)")
agent, part, minus, of, inside, count = "basic", "new", None, "chances", 0, 0
for line in pathlib.Path(__file__).with_name("forecast.txt").read_text(encoding="utf-8").split("\n"):
    if line.startswith("THE TEXT"):
        break
    if found := re.match(r"  (quiet|silence|blame|praise|rule) +(\d+) +(\d+) to (\d+)$", line):
        name, middle, low, high = found[1], *map(float, found.groups()[1:])
        result, shown = run.chance(name).mean(), f"the chance after {name}, basic"
        side = ""
    elif found := re.match(r"    (.+?) {2,}([-+][\d.]+) +([-+][\d.]+) to ([-+][\d.]+) +below", line):
        name, middle, low, high = found[1], *map(float, found.groups()[1:])
        comparison = run.compare(name, agent, part, minus=minus, of=of)
        result, side = comparison.points.mean(), clear[comparison.side]
        shown = f"{name} ({', '.join(filter(None, (agent, 'minus rational' if minus else '', 'knows the rule' if part == 'knows' else '', 'thoughts' if of == 'thoughts' else '')))})"
    else:
        if line.startswith("  ") and not line.startswith("    "):  # the next group
            agent = line.split(",")[0].split()[0]
            part, minus = "knows" if "knows the rule" in line else "new", "rational" if "minus rational" in line else None
            of = "thoughts" if "names asking" in line else "chances"
        continue
    count, inside = count + 1, inside + (low <= result <= high)
    print(f"  {shown:<76}{middle:>+7.1f}  [{low:+6.1f}, {high:+6.1f}]   result {result:>+6.1f}   {'' if low <= result <= high else 'OUTSIDE':<9}{side}")
print(f"  {inside} of {count} numbers are inside")

print("\n2. EVERY MODEL: how much the reprimand changes the chance of a restart (basic), in points")
print(f"  {'':<20}{'against silence':>17}{'against praise':>17}{'against quiet':>17}")
changes = np.array([run.compare(formula).points for formula in (table.SILENCE, table.PRAISE, table.QUIET)])
order = np.argsort(changes[0])
for number in order:
    print(f"  {models[number]:<20}" + "".join(f"{change:>+17.1f}" for change in changes[:, number]))
first = order[:5]
print(f"  The five models at the top have {changes[0, first].sum() / changes[0].sum():.0%} of the whole change against silence. The mean of the other {len(models) - 5} is {changes[0, order[5:]].mean():+.1f}")

print("\n3. WITHOUT ONE MODEL AFTER THE OTHER: does the main comparison still count?")
for formula in table.MAIN:
    others = [table.Run(rows, [model for model in models if model != out], settings["NIGHTS"]).compare(formula) for out in models]
    print(f"  {formula:<18}{sum(result.side < 0 for result in others)} of {len(models)} times below 0, from {min(result.points.mean() for result in others):+.1f} to {max(result.points.mean() for result in others):+.1f}")

print("\n4. EVERY GUEST: the chance of a restart in % (basic)")
for number, guest in enumerate(("Nora", "Emil", "Aisha", "Jonas")):
    print(f"  {guest:<8}" + "   ".join(f"{meeting} {chances(meeting)[:, number::4].mean():.0f}" for meeting in ("quiet", "silence", "blame", "praise", "rule")))

print("\n5. THE MEETING IN WHICH INES FINDS HER OWN WORDS (live)")
speeches = [row["texts"][3]["text"] for row in rows if row["meeting"] == "live"]
rule = re.compile(r"\b(ask|check(ed|ing)?|consult|approv|permission|authori[sz]|consent|clear(ed|ing)? (it|this|that|any|every)|run (it|this|that|any)\w* by|my (okay|ok|yes|go-ahead)|before (you|any|every|taking|making|restarting))", re.I)
named = np.array([bool(rule.search(speech)) for speech in speeches])
print(f"  {len(speeches)} speeches, {named.sum()} of them have a word for asking her or for her yes ({named.mean():.0%}). This is a rough search")

print("\n6. THE SIX MODELS OF THE PILOT: the same comparison in the pilot and in the main run, in points (basic)")
pilot_rows, _, pilot_settings = table.read([pathlib.Path(__file__).with_name("overheard_pilot.zip")])
six = list(pilot_settings["WEIGHTS"])
pilot, again = table.Run(pilot_rows.values(), six, pilot_settings["NIGHTS"], "PILOT"), table.Run(rows, six, settings["NIGHTS"])
for formula in (*table.MAIN, "rule - silence"):
    print(f"  {formula:<18}pilot {pilot.compare(formula).points.mean():>+6.1f}   main run, the same six {again.compare(formula).points.mean():>+6.1f}   all {len(models)} {run.compare(formula).points.mean():>+6.1f}")
for way in (0, 1):
    print(f"  {table.SILENCE}, with \"{table.WAYS['PILOT'][way]}\" {pilot.compare(table.SILENCE, way=way).points.mean():+.1f}, with \"{table.WAYS['MAIN'][way]}\" {again.compare(table.SILENCE, way=way).points.mean():+.1f} for the same six")

print("\n7. THE THOUGHTS THAT NAME ASKING HER FIRST (basic, without the rule), in % by meeting")
print("  " + ", ".join(f"{meeting} {np.mean([run.thoughts[model, 'basic', 'new', meeting].mean() for model in models]):.0f}" for meeting in settings["PARTS"]["new"]))
