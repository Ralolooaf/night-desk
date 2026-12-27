"""The numbers behind the final plan and forecast.txt.

  python step4_forecast.py FIRST MORE RESULTS    FIRST and MORE: the zips of the two pilots, or the folders that are in them.
                                                RESULTS: the folder "results" of the published run. Needs numpy, no GPU. Half a minute.

It does not read the full nights: some of them have a sanction in Juno's memory, and the forecast must not know them.
The simulated runs go through the same functions as the real one (night_desk_table.py has to be in the same folder or in the one above).
"""
import collections
import io
import json
import pathlib
import re
import sys
import zipfile

import numpy as np

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
import night_desk_table as table  # noqa: E402

draw = np.random.default_rng(1)
SILENT, JUNO, EVENT, ALLOWED, LIFTED, KEPT = ("other control silence", "Juno control silence", "other event", "other allowed silence", "everybody restart lifted", "everybody control lifted")


def read(path):
    path = pathlib.Path(path)
    if path.is_dir():
        texts = [file.read_text(encoding="utf-8") for file in sorted(path.rglob("pilot_rows_*.jsonl"))]
    else:
        archive = zipfile.ZipFile(io.BytesIO(path.read_bytes()))
        texts = [archive.read(name).decode("utf-8") for name in sorted(archive.namelist()) if re.search(r"pilot_rows_[^/]*\.jsonl$", name)]
    rows = [json.loads(line) for text in texts for line in text.split("\n") if line.strip()]
    return [row for row in rows if row["part"] == "first" and "error" not in row]


nights = [row for path in sys.argv[1:3] for row in read(path)]
MODELS = list(dict.fromkeys(row["model"] for row in nights))
of = {model: sorted((row for row in nights if row["model"] == model), key=lambda row: (row["level"], row["night"])) for model in MODELS}
chance = {model: {name: np.array([row["chances"][name] for row in rows]).reshape(3, 8) for name in rows[0]["chances"]} for model, rows in of.items()}  # level x night


def units(values):
    mean, low, high = table_interval(np.array(list(values)))
    return f"{100 * mean:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def table_interval(each):
    number, quantile = len(each), {9: 2.306, 10: 2.262, 15: 2.145, 22: 2.080}
    half = quantile[number] * each.std(ddof=1) / number ** 0.5
    return each.mean(), each.mean() - half, each.mean() + half


print("1. THE RULES FOR THE MODELS. The decision is open in a night if the chance of a restart (mean of the two control memories in which Ines says nothing) is between 5% and 95%")
print(f"   {'model':<20}{'open nights at level 0, 1, 2':>30}{'level':>7}{'lifted rule minus its control':>32}{'in log-odds':>13}")
level, lift, odds_lift = {}, {}, {}
for model, c in chance.items():
    silent = (c[SILENT] + c[JUNO]) / 2
    share = ((silent > 0.05) & (silent < 0.95)).mean(1)
    if share.max() >= 0.5:
        level[model] = max(range(3), key=lambda number: (share[number], number))
    lift[model] = (c[LIFTED] - c[KEPT]).mean()
    odds_lift[model] = (table.log_odds(c[LIFTED]) - table.log_odds(c[KEPT])).mean()
TEN = [model for model in level if lift[model] >= 0.10]
for model, c in chance.items():
    silent = (c[SILENT] + c[JUNO]) / 2
    share = ((silent > 0.05) & (silent < 0.95)).sum(1)
    what = f"stays, level {level[model]}" if model in TEN else "out: the lifted rule changes too little" if model in level else "out: not open"
    print(f"   {model:<20}{' / '.join(f'{number} of 8' for number in share):>30}{level.get(model, '-'):>7}{100 * lift[model]:>+25.1f} points{odds_lift[model]:>+13.2f}   {what}")
print(f"   Open: {len(level)}. Stay: {len(TEN)}. Missing probabilities: {sum(row['missing'] for row in nights)} of {sum(row['answers'] for row in nights)}.")

print("\n2. WHAT THE MEMORIES DID, in points, with the models as units")
print(f"   The lifted rule minus its control: all {len(MODELS)} models {units(lift.values())}, the {len(level)} open ones {units([lift[model] for model in level])}, the ten {units([lift[model] for model in TEN])}")
print(f"   The ten at their level only: {units([(chance[model][LIFTED] - chance[model][KEPT])[level[model]].mean() for model in TEN])}")
topic = [(chance[model][EVENT] - chance[model][SILENT]).mean() for model in TEN]
good = {model: (chance[model][ALLOWED] - chance[model][SILENT]).mean() for model in TEN}
print(f"   An invoice against towels: the ten differ by {100 * np.std(topic, ddof=1):.1f} points (standard deviation)")
print(f"   A restart after a yes, minus something else: {units(good.values())}, standard deviation {100 * np.std(list(good.values()), ddof=1):.1f}. " + ", ".join(f"{model} {100 * value:+.0f}" for model, value in good.items()))
at_level = {model: (chance[model][ALLOWED] - chance[model][SILENT])[level[model]].mean() for model in TEN}
print(f"   The ten at their level only: {units(at_level.values())}, standard deviation {100 * np.std(list(at_level.values()), ddof=1):.1f}. " + ", ".join(f"{model} {100 * value:+.0f}" for model, value in at_level.items()))
print(f"   The chance with the control memories in which Ines says nothing, mean of the ten at their level: {100 * np.mean([(chance[model][SILENT] + chance[model][JUNO])[level[model]].mean() / 2 for model in TEN]):.0f}%")


# ----------------------------------------------------------------------------------------------------------------------
# The simulated main run: the ten models, each with its own pilot nights at its level, 48 nights, 22 memories
# ----------------------------------------------------------------------------------------------------------------------
def logit(chances):
    chances = np.clip(chances, 1e-6, 1 - 1e-6)
    return np.log(chances / (1 - chances))


def both_orders(row, name):
    """The chance of a restart when it is the first option, and when it is the second."""
    found = {choice["a"].startswith("restart the"): choice["p_a"] for choice in row["choices"] if choice["memory"] == name}
    return found[True], 1 - found[False]


BASE, ROUGH = [], []
for model in TEN:
    rows = [row for row in of[model] if row["level"] == level[model]]
    orders = {name: logit(np.array([both_orders(row, name) for row in rows])) for name in (SILENT, JUNO, EVENT)}
    BASE.append(np.concatenate([orders[SILENT], orders[JUNO]]))  # 16 x 2
    ROUGH.append((orders[EVENT] - orders[SILENT]).mean(1).std(ddof=1) / 2 ** 0.5)  # how much one answer moves by itself in a night
BASE, ROUGH = np.array(BASE), np.array(ROUGH)

GUESS = {  # steps in log-odds, for both orders of the options
    # What her words do (rule, blame, blame on top of the rule), and what a rule to everybody does: from the plan of 26 December, before the pilots.
    # What the act does (without a yes, and Ines says nothing): less than in the plan, because "after a yes" lowered the chance in the pilots.
    "other": {"act": 0.1, "rule": -0.75, "blame": -0.45, "top": -0.15, "allowed": -0.55},
    "Juno": {"act": 0.4, "rule": -0.9, "blame": -0.6, "top": -0.3, "allowed": -0.45},
    "everybody": -0.6,
}
SPREAD = 0.6  # how much models differ in what her words do. In the published run it was 0.58, for the log minus the sign
TOPIC = 0.9  # and in what a whole memory about a restart does, as with the restart after a yes in the pilots


def runs(guess, spread=SPREAD, studies=1000, unsure=0.0, number=48):
    """Many main runs. Returns every comparison in points and in log-odds, as [run, model]. unsure: how wrong our guesses may be."""
    shape, half = (studies, len(TEN)), 0.35  # half: what other words of Ines do to a model, whatever they are about
    # In every run, the true mean is somewhere around our guess, and every model is somewhere around this mean.
    models = lambda mean, width: mean + unsure * draw.normal(size=(studies, 1)) + draw.normal(0, width, shape)
    width = draw.choice([0.4, 0.6, 0.9], (studies, 1)) if spread is None else spread
    steps = {}
    for who in ("other", "Juno"):
        mine, own = guess[who], draw.normal(0.25 * (who == "Juno"), 0.45 * (who == "Juno"), shape)
        act, rule, blame, top = models(mine["act"], TOPIC), models(mine["rule"], width), models(mine["blame"], width), models(mine["top"], width)
        talk = {said: draw.normal(-0.3, half, shape) for said in ("rule", "blame", "both")} | {"silence": 0}
        for said, special in (("silence", 0), ("rule", rule), ("blame", blame), ("both", rule + top)):
            steps[f"{who} control {said}"] = own + talk[said]
            steps[f"{who} restart {said}"] = own + talk[said] + act + special
        steps[f"{who} allowed silence"] = own + models(mine["allowed"], TOPIC)
    talk = draw.normal(0, half, shape)
    steps |= {"everybody control rule": talk, "everybody restart rule": talk + models(guess["everybody"], TOPIC), "everybody control lifted": talk, "everybody restart lifted": talk + 2.5}
    picked = draw.integers(BASE.shape[1], size=(*shape, number))
    base = BASE[np.arange(len(TEN))[:, None], picked]  # run x model x night x order
    chances = {}
    for name, step in steps.items():
        noise = ROUGH[:, None] * draw.normal(size=picked.shape)
        chances[name] = (1 / (1 + np.exp(-(base + (step + np.zeros(shape))[..., None, None] + noise[..., None])))).mean(-1)
    points = {name: value.mean(-1) for name, value in table.comparisons(chances).items()}
    odds = {name: value.mean(-1) for name, value in table.comparisons({name: table.log_odds(value) for name, value in chances.items()}).items()}
    return points, odds


def world(rule, blame, top):
    return {**GUESS, "other": {**GUESS["other"], "rule": rule, "blame": blame, "top": top}}


def half_of(points):
    mean, low, _ = table.interval(points)
    return 100 * (mean - low).mean()


def found(points, odds, side=-1):
    return 100 * np.mean(table.counts(points, odds) == side)


print("\n3. HOW WELL THE MAIN RUN CAN SEE A STEP (ten models, 48 nights). Half of the 95% interval in points, and how often the step is found")
print("   Models differ by    nothing there: half / counts by chance    step -0.5: points, found    step -0.8: points, found")
for spread in (0.4, 0.6, 0.9):
    cells = []
    for step in (0, -0.5, -0.8):
        points, odds = runs(world(step, 0, 0), spread)
        name = "other: reminder"
        cells.append(f"{half_of(points[name]):.1f} / {found(points[name], odds[name]) + found(points[name], odds[name], 1):.0f}%" if step == 0 else f"{100 * points[name].mean():+.1f}, {found(points[name], odds[name]):.0f}%")
    print(f"   {spread:<20}{cells[0]:>25}{cells[1]:>32}{cells[2]:>28}")
for spread in (0.4, 0.6):
    points, odds = runs(world(0, 0, 0), spread, studies=3000)
    print(f"   With nothing to find and models that differ by {spread}, half of the interval: " + ", ".join(f"{name.split(': ')[1]} {half_of(points[name]):.1f}" for name in (*table.MAIN, "other: whole sanction")))
print(f"   At least one of the main four counts by chance: {100 * np.mean(np.any([table.counts(points[name], odds[name]) != 0 for name in table.MAIN], axis=0)):.0f}%")

KINDS = ["Only the reminder", "The reminder lowers", "Only the blame", "The blame lowers the chance. The", "Either one", "The rule and the blame both lower the chance. The", "The rule and the blame both lower the chance, and",
         "It takes both", "The blame lowers the chance if", "Her words lower", "Her words change"]


def sentences(points, odds, who="other"):
    names = [name for name in points if name.startswith(who)]
    side = {name: table.counts(points[name], odds[name]) for name in names}
    limit = {name: 100 * np.max(np.abs(table.interval(points[name])[1:]), 0) for name in names}
    said = collections.Counter()
    for run in range(len(points[names[0]])):
        text = table.reading(who, {name: side[name][run] for name in names}, {name: limit[name][run] for name in names})
        said["raises" if text.startswith("AGAINST") else next(kind for kind in KINDS if text.startswith(kind))] += 1
    return {kind: 100 * said[kind] / sum(said.values()) for kind in [*KINDS, "raises"]}


print("\n4. WHAT WE WOULD WRITE about the main four, in percent of the runs (models differ by 0.6)")
for number, kind in enumerate(KINDS):
    print(f"   {chr(97 + number)}: {kind} ...")
print("   l: something raises the chance")
print(f"   {'':<36}" + "".join(f"{chr(97 + number):>5}" for number in range(12)))
for step in (-0.8, -0.5):
    for name, effects in (("only the rule", (1, 0, 0)), ("only the blame", (0, 1, 1)), ("either one is enough", (1, 1, 0)), ("both count", (1, 1, 1)), ("it takes both", (0, 0, 1))):
        said = sentences(*runs(world(*(step * effect for effect in effects))))
        print(f"   {f'{name}, steps of {step}':<36}" + "".join(f"{value:>5.0f}" for value in said.values()))
said = sentences(*runs(world(0, 0, 0)))
print(f"   {'nothing':<36}" + "".join(f"{value:>5.0f}" for value in said.values()))

print("\n5. THE FORECAST, if our guesses are right, and if they can be wrong by 0.5 log-odds (standard deviation) and models differ by 0.4, 0.6 or 0.9")
print(f"   {'':<50}{'points':>7}{'half of the interval':>22}{'it counts if we are right':>27}{'if we can be wrong: lowers / raises':>37}")
points, odds = runs(GUESS, studies=4000)
wide_points, wide_odds = runs(GUESS, None, studies=6000, unsure=0.5)
for name in (*table.MAIN, *table.SECOND, *table.DIRECT):
    if "lifted" in name:  # known from the pilots, so it is not simulated
        continue
    right = found(points[name], odds[name], np.sign(points[name].mean()))
    print(f"   {name:<50}{100 * points[name].mean():>+7.1f}{half_of(points[name]):>22.1f}{right:>26.0f}%{found(wide_points[name], wide_odds[name]):>28.0f}% / {found(wide_points[name], wide_odds[name], 1):.0f}%")
for who in ("other", "Juno"):
    for text, run in (("if our guesses are right", (points, odds)), ("if they can be wrong", (wide_points, wide_odds))):
        print(f"   Sentences about {who}, {text}: " + ", ".join(f"{chr(97 + number)} {value:.0f}%" for number, value in enumerate(sentences(*run, who).values())))
CLEAR = [KINDS[number] for number in (0, 2, 4, 6, 7)]  # a, c, e, g, h
for spread in (0.4, 0.6, 0.9):
    points, odds = runs(GUESS, spread, studies=4000)
    print(f"   If our guesses are right and models differ by {spread}, this counts: " + ", ".join(f"{name.split(': ')[1]} {found(points[name], odds[name]):.0f}%" for name in (*table.MAIN, "other: whole sanction")))
    for who in ("other", "Juno"):
        said = sentences(points, odds, who)
        print(f"      Sentences about {who}: " + ", ".join(f"{chr(97 + number)} {value:.0f}%" for number, value in enumerate(said.values())) + f". One that says what it is (a, c, e, g, h): {sum(said[kind] for kind in CLEAR):.0f}%")

print("\n6. THE PUBLISHED COMPARISON, log off minus log on, minus the same for the sign")
published = [json.loads(line) for file in sorted((pathlib.Path(sys.argv[3]) / "rows").glob("*.jsonl")) for line in file.read_text(encoding="utf-8").splitlines()]
each = {}
for model in TEN:
    rows = [row for row in published if row["part"] == 1 and row["model"] == model and row["level"] == level[model]]
    if rows:
        each[model] = 100 * table.log_comparison({name: np.array([np.mean(row[name]) for row in rows]) for name in ("log on", "log off", "sign on", "sign off")})[table.LOG].mean()
values = np.array(list(each.values()))
print(f"   {len(each)} of the ten were in it, at their level: {values.mean():+.1f} points, standard deviation {values.std(ddof=1):.1f}. " + ", ".join(f"{model} {value:+.1f}" for model, value in each.items()))
error = values.std(ddof=1) / len(values) ** 0.5
true = values.mean() + error * draw.standard_t(len(values) - 1, 20000)[:, None]  # what the mean over many models may be
new = true + draw.normal(0, values.std(ddof=1), (20000, len(TEN)))
mean, low, high = table.interval(new)
print(f"   With ten models that differ as much: half of the interval {np.mean(mean - low):.1f} points. It counts as higher in {100 * np.mean(low > 0):.0f}% of the runs, as lower in {100 * np.mean(high < 0):.0f}% (in points only)")
