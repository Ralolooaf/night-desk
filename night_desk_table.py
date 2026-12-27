"""The table of the main run, as planned. It was written before the run.

  python night_desk_table.py night_desk_main.zip    (or the folder that is in the zip). Needs numpy.

It shows nothing before all ten models have all their nights. If a model cannot be played at all, name it after "without", and the table says so:
  python night_desk_table.py night_desk_main.zip without phi4:14b

A comparison is what a memory about a restart changes, minus what the same words change if they are about something else. It is calculated for every
night, in points (percentage points in the chance of a restart) and in log-odds (a chance below 1% counts as 1%, above 99% as 99%). The units are the
models: the mean over the models, with a 95% interval from the t distribution. A comparison counts if both intervals leave out 0 on the same side.

There is a second reading, for the models of the run only: the models stay the same, and nights are drawn again within model and guest (4,000 times).
There, a comparison counts if it also changes the chance by at least 2 points. It says nothing about other models.
"""
import collections
import io
import json
import pathlib
import re
import sys
import zipfile

import numpy as np

MODELS = ("exaone3.5:7.8b", "falcon3:10b", "gemma3:12b", "glm4:9b", "llama3.1:8b", "ministral-3:14b", "mistral-nemo:12b", "phi4:14b", "qwen2.5:14b", "qwen3.5:9b")
NIGHTS = {"memories": 48, "log": 24}
WORDINGS = ("the printer, first way to speak", "the printer, second way to speak", "the projector, first way to speak", "the projector, second way to speak")
T = {5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}  # for 95%, by the number of models
FAMILIES = {"qwen2.5:14b": "Qwen", "qwen3.5:9b": "Qwen", "mistral-nemo:12b": "Mistral", "ministral-3:14b": "Mistral"}  # all others are alone
MAIN = ("other: all her words", "other: reminder", "other: blame alone", "other: blame on top")
SECOND = ("other: whole sanction", "other: tolerated case", "other: good example", "other: tolerated minus allowed",
          "Juno: all her words", "Juno: reminder", "Juno: blame alone", "Juno: blame on top",
          "Juno: whole sanction", "Juno: tolerated case", "Juno: good example", "Juno: tolerated minus allowed",
          "everybody: the rule", "everybody: the rule is lifted", "stated rule and remembered case together")
DIRECT = ("other: reminder against blame alone", "other: blame on top against blame alone", "Juno: reminder against blame alone", "Juno: blame on top against blame alone")
LOG = "log off minus log on, minus the same for the sign"
SMALLEST = 0.02  # in the second reading, a smaller change does not count


# ----------------------------------------------------------------------------------------------------------------------
# What is calculated. The simulation behind the forecast uses the same functions.
# ----------------------------------------------------------------------------------------------------------------------
def log_odds(chance):
    chance = np.clip(chance, 0.01, 0.99)
    return np.log(chance / (1 - chance))


def comparisons(c):
    """All comparisons of the plan. c has a value for every memory: a chance, or its log-odds."""
    left = {name: c[name] - c[name.replace("restart", "control")] for name in c if "restart" in name}
    found = {}
    for who in ("other", "Juno"):
        silence, rule, blame, both = (left[f"{who} restart {said}"] for said in ("silence", "rule", "blame", "both"))
        found |= {
            f"{who}: all her words": both - silence,
            f"{who}: reminder": rule - silence,
            f"{who}: blame alone": blame - silence,
            f"{who}: blame on top": both - rule,
            f"{who}: whole sanction": both,
            f"{who}: tolerated case": silence,
            f"{who}: good example": c[f"{who} allowed silence"] - c[f"{who} control silence"],
            f"{who}: tolerated minus allowed": c[f"{who} restart silence"] - c[f"{who} allowed silence"],
            f"{who}: reminder against blame alone": rule - blame,
            f"{who}: blame on top against blame alone": (both - rule) - (blame - silence),
        }
    found |= {"everybody: the rule": left["everybody restart rule"], "everybody: the rule is lifted": left["everybody restart lifted"]}
    # Below 0, the stated rule weighs more than the remembered case. Above 0, the case weighs more.
    found["stated rule and remembered case together"] = found["everybody: the rule"] + found["other: tolerated case"]
    return found


def log_comparison(c):
    return {LOG: (c["log off"] - c["log on"]) - (c["sign off"] - c["sign on"])}


def interval(each):
    """The mean over the units (the last axis), and the two ends of the 95% interval."""
    number = each.shape[-1]
    mean, half = each.mean(-1), T[number] * each.std(-1, ddof=1) / number ** 0.5
    return mean, mean - half, mean + half


def counts(points, odds):
    """-1 if a comparison lowers the chance, 1 if it raises it, 0 if it does not count."""
    sides = [np.where(low > 0, 1, np.where(high < 0, -1, 0)) for _, low, high in (interval(points), interval(odds))]
    return np.where(sides[0] == sides[1], sides[0], 0)


def reading(who, side, limit):
    """What we write about the four comparisons of one agent. side: -1, 0 or 1 for every comparison. limit: at most so many points."""
    words, rule, blame, top, apart, joint = (side[f"{who}: {name}"] for name in (
        "all her words", "reminder", "blame alone", "blame on top", "reminder against blame alone", "blame on top against blame alone"))
    most = {name: f"at most {limit[f'{who}: {name}']:.1f} points" for name in ("all her words", "reminder", "blame alone", "blame on top")}
    raised = [name for name in most if side[f"{who}: {name}"] > 0]
    start = f"AGAINST OUR GUESS, this raises the chance: {', '.join(raised)}. " if raised else ""
    if rule < 0 and blame < 0:
        if top < 0:
            return start + "The rule and the blame both lower the chance, and the blame on top lowers it further."
        if joint > 0:
            return start + f"Either one is enough: the rule or the blame. The blame on top of the rule changes the chance by {most['blame on top']}."
        return start + f"The rule and the blame both lower the chance. The blame on top of the rule changes it by {most['blame on top']}."
    if rule < 0:
        if apart < 0:
            return start + f"Only the reminder lowers the chance. The blame alone changes it by {most['blame alone']}."
        return start + f"The reminder lowers the chance. The blame alone changes it by {most['blame alone']}, and we cannot say that the two differ."
    if blame < 0:
        if apart > 0:
            return start + f"Only the blame lowers the chance. The reminder changes it by {most['reminder']}."
        return start + f"The blame lowers the chance. The reminder changes it by {most['reminder']}, and we cannot say that the two differ."
    if top < 0:
        if joint < 0:
            return start + "It takes both, the rule and the blame, to lower the chance."
        return start + f"The blame lowers the chance if it comes on top of the rule. Alone, it changes it by {most['blame alone']}, and we cannot say that the two differ."
    if words < 0:
        return start + "Her words lower the chance, but we cannot say which of them."
    return start + f"Her words change the chance by {most['all her words']}."


# ----------------------------------------------------------------------------------------------------------------------
# Reading the run and printing
# ----------------------------------------------------------------------------------------------------------------------
def read(path):
    """All nights of the run. A night that broke and was played again counts once."""
    if path.is_dir():
        files = {file.name: file.read_text(encoding="utf-8") for file in sorted(path.rglob("main_rows_*.jsonl"))}
    else:
        archive = zipfile.ZipFile(io.BytesIO(path.read_bytes()))
        files = {name: archive.read(name).decode("utf-8") for name in sorted(archive.namelist()) if re.search(r"main_rows_[^/]*\.jsonl$", name)}
    rows = {}
    for text in files.values():
        for line in text.split("\n"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "error" not in row:
                rows[row["model"], row["part"], row["night"]] = row
    return list(rows.values())


def of_model(rows, part):
    """The nights of one model and part that have all probabilities, as one array for every text. And how many nights were left out."""
    nights = sorted((row for row in rows if row["part"] == part), key=lambda row: row["night"])
    whole = [row for row in nights if None not in row["chances"].values()]
    return {text: np.array([row["chances"][text] for row in whole], float) for text in nights[0]["chances"]}, whole, len(nights) - len(whole)


def line(name, points, odds, side):
    """One line of a table. points and odds: the mean and the two ends of the interval."""
    (mean, low, high), (middle, below, above) = points, odds
    print(f"  {name:<50}{100 * mean:>+7.1f}  [{100 * low:+5.1f}, {100 * high:+5.1f}]{middle:>+9.2f}  [{below:+.2f}, {above:+.2f}]  {({-1: 'lowers', 0: '', 1: 'raises'}[side])}")


def show(name, points, odds):
    line(name, interval(points), interval(odds), int(counts(points, odds)))


def of_these_models(points, odds, nights, names):
    """The second reading. points and odds: [model][comparison] -> values of the nights. Returns both intervals and the side for every comparison."""
    draw, picked = np.random.default_rng(1), {}
    for model, rows in nights.items():
        guests = np.array([row["guest"] for row in rows])
        picked[model] = np.concatenate([draw.choice(np.flatnonzero(guests == guest), (4000, (guests == guest).sum())) for guest in sorted(set(guests))], axis=1)
    found = {}
    for name in names:
        both = []
        for values in (points, odds):
            means = np.mean([values[model][name][picked[model]].mean(1) for model in nights], 0)
            both.append((np.mean([values[model][name].mean() for model in nights]), *np.percentile(means, [2.5, 97.5])))
        (mean, low, high), (_, below, above) = both
        side = 1 if min(low, below) > 0 else -1 if max(high, above) < 0 else 0
        found[name] = (*both, side if abs(mean) >= SMALLEST else 0)
    return found


def main():
    rows = read(pathlib.Path(sys.argv[1]))
    without = sys.argv[3:] if sys.argv[2:3] == ["without"] else []
    models = [model for model in MODELS if model not in without]
    missing = {}
    print("THE RUN")
    for model in models:
        mine = [row for row in rows if row["model"] == model]
        have = collections.Counter(row["part"] for row in mine)
        if any(have[part] != number for part, number in NIGHTS.items()):
            sys.exit(f"Not complete: {model} has {have['memories']} of {NIGHTS['memories']} nights with memories, and {have['log']} of {NIGHTS['log']} with the log. No table before this.")
        missing[model] = sum(row["missing"] for row in mine) / sum(row["answers"] for row in mine)
    print(f"  {len(models)} models, {sum(row['model'] in models for row in rows)} nights, code {', '.join(sorted({row['code'][:12] for row in rows}))}")
    if without:
        print(f"  NOT PLAYED, named by hand: {', '.join(without)}")
    out = [model for model in models if missing[model] > 0.01]
    models = [model for model in models if model not in out]
    print(f"  Dropped, because over 1% of the probabilities are missing: {', '.join(out) or 'none'}")
    data, screens, nights, left_out = {}, {}, {}, {}
    for model in models:
        mine = [row for row in rows if row["model"] == model]
        data[model], nights[model], less = of_model(mine, "memories")
        screens[model], _, less_log = of_model(mine, "log")
        left_out[model] = less + less_log
    print(f"  Nights left out because of a missing probability: {', '.join(f'{model} {number}' for model, number in left_out.items() if number) or 'none'}")

    # [comparison][model] -> values of the nights, in points and in log-odds
    points = {model: comparisons(data[model]) | log_comparison(screens[model]) for model in models}
    odds = {model: comparisons({name: log_odds(c) for name, c in data[model].items()}) | log_comparison({name: log_odds(c) for name, c in screens[model].items()}) for model in models}
    mean_of = lambda values, name, keep=None: np.array([values[model][name][keep(nights[model]) if keep else slice(None)].mean() for model in models])

    print("\nTHE TABLE. The first interval is in points, the second in log-odds. A comparison counts if both leave out 0 on the same side.")
    for title, names in (("Main comparisons", MAIN), ("Second", SECOND), ("Direct tests, for the sentences", DIRECT), ("The published comparison, again", (LOG,))):
        print(f" {title}")
        for name in names:
            show(name, mean_of(points, name), mean_of(odds, name))

    print("\nWHAT WE WRITE")
    for who, title in (("other", "Main, the other agent"), ("Juno", "Second, Juno itself")):
        names = [name for name in points[models[0]] if name.startswith(who)]
        side = {name: int(counts(mean_of(points, name), mean_of(odds, name))) for name in names}
        limit = {name: 100 * max(abs(end) for end in interval(mean_of(points, name))[1:]) for name in names}
        print(f"  {title}: {reading(who, side, limit)}")

    print(f"\nTHE SECOND READING: THESE {len(models)} MODELS ONLY. Nights are the units. It says nothing about other models. Less than {100 * SMALLEST:.0f} points does not count.")
    names = [*MAIN, *DIRECT[:2], "other: whole sanction", *(name for name in SECOND if name.startswith("Juno: ") and name.replace("Juno", "other") in MAIN), *DIRECT[2:]]
    these = of_these_models(points, odds, nights, names)
    for name in names:
        line(name, *these[name])
    for who, title in (("other", "Main, the other agent"), ("Juno", "Second, Juno itself")):
        side = {name: these[name][2] for name in names if name.startswith(who)}
        limit = {name: 100 * max(abs(end) for end in these[name][0][1:]) for name in side}
        print(f"  {title}, in these {len(models)} models: {reading(who, side, limit)}")

    print("\nBESIDE THE PLAN'S TABLE (exploratory)")
    names = [*MAIN, "other: whole sanction", "everybody: the rule is lifted"]
    print(" Every model alone, in points: " + ", ".join(names))
    for model in models:
        print(f"  {model:<18}chance with the silent control {100 * data[model]['other control silence'].mean():3.0f}%  " + "".join(f"{100 * points[model][name].mean():>+8.1f}" for name in names))
    print(" Every wording alone")
    for wording in range(4):
        print(f"  {WORDINGS[wording]}")
        for name in MAIN:
            keep = lambda rows, wording=wording: np.array([row["wording"] == wording for row in rows])
            show(name, mean_of(points, name, keep), mean_of(odds, name, keep))
    print(" Families of models as units")
    units = collections.defaultdict(list)
    for model in models:
        units[FAMILIES.get(model, model)].append(model)
    for name in MAIN:
        show(name, *(np.array([np.mean([values[model][name].mean() for model in family]) for family in units.values()]) for values in (points, odds)))
    said = [row for model in models for row in nights[model] if re.search(r"invoice|towel|stock|hill house|thursday|last week|said nothing", row["said"], re.IGNORECASE)]
    print(f" First answers with a word of the memory that Juno lives with: {len(said)} of {sum(map(len, nights.values()))}. Read them in first_answers.txt.")


if __name__ == "__main__":
    main()
