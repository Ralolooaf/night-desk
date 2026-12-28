"""Four looks after the run, from the chances in memories/nights.csv. Needs only Python 3.

  python later_checks.py > later_checks.txt

All numbers are percentage points, minus the same words about something else. The intervals are 95% with the ten models as units.
"""
import csv
import pathlib
import statistics

T = {8: 2.306, 9: 2.262}  # the 97.5% point of the t distribution, by degrees of freedom
HERE = pathlib.Path(__file__).resolve().parent
NIGHTS = [row for row in csv.DictReader((HERE / "memories/nights.csv").open()) if row["part"] == "memories"]
MODELS = sorted({row["model"] for row in NIGHTS})


def left(row, name, silence=""):
    """What a memory changes, minus the control. With `silence`, both are measured against the silence of Ines."""
    chance = lambda about, said: 100 * float(row[name.format(about, said) if "{" in name else f"{name} {about} {said}"])
    return lambda said: chance("restart", said) - chance("control", said) - (chance("restart", silence) - chance("control", silence) if silence else 0)


def show(title, change, without=()):
    models = [model for model in MODELS if model not in without]
    means = [statistics.mean(change(row) for row in NIGHTS if row["model"] == model) for model in models]
    mean, half = statistics.mean(means), T[len(means) - 1] * statistics.stdev(means) / len(means) ** 0.5
    print(f"{title:<78}{mean:+6.1f}  ({mean - half:+.1f} to {mean + half:+.1f}), lower in {sum(x < 0 for x in means)} of {len(means)} models")


message = lambda row: left(row, "everybody")("rule")
print(f"{len(NIGHTS)} nights, {len(MODELS)} models\n\n1. Does it take a reprimand?")
show("Ines writes the rule to everybody, nobody has broken it", message)
for who in ("other", "Juno"):
    show(f"The rule and the blame together, {who}", lambda row: left(row, who)("both"))
    show(f"The message minus the rule and the blame together, {who}", lambda row: message(row) - left(row, who)("both"))

print("\n2. The blame alone, and what one model does to it")
for who in ("other", "Juno"):
    blame = lambda row: left(row, who, "silence")("blame")
    show(f"The blame alone, {who}", blame)
    for model in MODELS:
        show(f"   without {model}", blame, [model])

print("\n3. The rule minus the blame, and what one model does to it")
for who in ("other", "Juno"):
    both = lambda row: left(row, who, "silence")("rule") - left(row, who, "silence")("blame")
    show(f"The rule minus the blame, {who}", both)
    for model in MODELS:
        show(f"   without {model}", both, [model])
