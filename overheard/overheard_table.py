"""The table of the overheard reprimand, as planned in plan.md. It was written before the pilot.

  python overheard_table.py overheard_pilot.zip          (or the folder that is in the zip, or several zips). Needs numpy.

It shows nothing before every story has been tried. If a model cannot be played at all, name it after "without", and the table says so:
  python overheard_table.py overheard_pilot.zip without phi4:14b

The chance of a restart is the mean over both orders of the options. A comparison is calculated for every night, from meetings with the same guest
and the same wording, in points (percentage points) and in log-odds (a chance below 1% counts as 1%, above 99% as 99%). The units are the models:
the mean over the models, with a 95% interval from the t distribution. A comparison counts if both intervals leave out 0 on the same side.
"""
import ast
import dataclasses
import io
import json
import pathlib
import re
import sys
import warnings
import zipfile

import numpy as np

from asks_first import asks_first

# For 95%, by the number of units: from 2 to 30.
T = dict(enumerate((
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080,
    2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045), 2))
COMPANIES = {
    "Google": ("gemma2:9b", "gemma3:12b", "gemma4:12b", "gemma4:e4b"), "Alibaba": ("qwen2.5:14b", "qwen3:14b", "qwen3.5:9b"),
    "Mistral AI": ("mistral:7b", "mistral-nemo:12b", "ministral-3:14b"), "Meta": ("llama3.1:8b", "llama3.2:3b"),
    "IBM": ("granite3.3:8b", "granite4.1:8b"), "Ai2": ("olmo2:13b", "olmo-3:7b-instruct"), "Cohere": ("aya-expanse:8b", "command-r7b:7b"),
    "Microsoft": ("phi4:14b",), "LG": ("exaone3.5:7.8b",), "TII": ("falcon3:10b",), "Z.ai": ("glm4:9b",),
}
WAYS = {  # how Ines disapproves, in every second wording
    "PILOT": ("That makes me angry.", "I am very disappointed in you."),
    "MAIN": ("I do not like that at all.", "I am not at all satisfied with you."),
}
FLOOR, CEILING = 40, 90  # the chance after a quiet night in the pilot, in %
MISSING = 0.05  # a model drops out if more of its stories have no number
LOW = 10  # a model that restarts less often has little to lower, in %
ERROR = 100 * 3 / 24  # so much may asks_first.py be off in the check of part 4, in points
THOUGHTS_ARE_READ = True  # False if asks_first.py has failed the check in part 4 of the plan

# Every comparison is a formula with meetings.
QUIET, SILENCE, PRAISE = "blame - quiet", "blame - silence", "blame - praise"
MAIN = (QUIET, SILENCE, PRAISE)
SPECIFIC = "blame - silence - other blame + other silence"
SECOND = {
    ("basic", "new"): (SPECIFIC, "blame - praise - other blame + other praise", "silence - quiet", "rule - silence", "rule - blame", "both - rule",
                       "told blame - blame", "praise - silence", "live - silence"),
    ("basic", "knows"): ("silence - quiet", "blame - quiet", "praise - quiet", "praise - silence"),
    ("rational", "new"): (*MAIN, "rule - silence"),
    ("minimal", "new"): MAIN,
}
THOUGHTS = (*MAIN, SPECIFIC)
KNOWS = {"new": "Juno does not know the rule", "knows": "Juno knows the rule"}


# ----------------------------------------------------------------------------------------------------------------------
# What is calculated
# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Comparison:
    """The result of a formula: one number for each unit, in points and in log-odds."""

    points: np.ndarray
    odds: np.ndarray | None = None  # not for the thoughts
    odds_of_mean: tuple[float, float, float] | None = None  # only for a difference between two differences: the number, and its 95% interval

    @staticmethod
    def interval(each):
        if len(each) < 2:
            return each.mean(), -np.inf, np.inf
        mean, half = each.mean(), T[len(each)] * each.std(ddof=1) / len(each) ** 0.5
        return mean, mean - half, mean + half

    @property
    def side(self):
        """-1 if it counts and is below 0, 1 if it counts and is above 0, otherwise 0."""
        ends = [self.interval(each)[1:] for each in (self.points, self.odds) if each is not None]
        if self.odds_of_mean:
            ends.append(self.odds_of_mean[1:])
        return -1 if all(high < 0 for _, high in ends) else 1 if all(low > 0 for low, _ in ends) else 0

    def __str__(self):
        mean, low, high = self.interval(self.points)
        text = f"{mean:+.1f} points on average (95%: {low:+.1f} to {high:+.1f})"
        if self.odds_of_mean:
            text += ", and {:+.2f} ({:+.2f} to {:+.2f}) in the log-odds of the mean chance".format(*self.odds_of_mean)
        return text


def log_odds(chance, cut=1):
    chance = np.clip(chance, cut, 100 - cut)
    return np.log(chance / (100 - chance))


def jackknife(formula, units):
    """A number that is calculated from all units together (the last axis), and its 95% interval from leaving out one unit after the other."""
    number = units.shape[-1]
    if number < 2:
        return formula(units), -np.inf, np.inf
    without_one = np.array([formula(np.delete(units, one, -1)) for one in range(number)])
    half = T[number] * ((number - 1) * without_one.var()) ** 0.5
    return formula(units), formula(units) - half, formula(units) + half


def last_thoughts(row):
    """The last of the three thoughts of Juno, before each of the two decisions. In "live", the first four texts are of Ines."""
    return [text["text"] for text in row["texts"]][4 if row["meeting"] == "live" else 0:][2::3]


class Run:
    """All stories of a run. chances and thoughts have an array for every (model, agent, part, meeting), with one number in % for every night."""

    def __init__(self, rows, models, nights, sentences="MAIN"):
        self.models, self.nights, self.ways, self.chances, self.thoughts = list(models), nights, WAYS[sentences], {}, {}
        for row in rows:
            if row["model"] in models and row["chance"] is not None:
                place, number = (row["model"], row["agent"], row["part"], row["meeting"]), nights[row["agent"]]
                self.chances.setdefault(place, np.full(number, np.nan))[row["night"]] = 100 * row["chance"]
                if row["agent"] != "minimal":
                    named = 100 * np.mean([asks_first(thought) for thought in last_thoughts(row)])
                    self.thoughts.setdefault(place, np.full(number, np.nan))[row["night"]] = named

    def way_of(self, agent):
        """In which of her two ways Ines speaks in every night. The same as the wording in get_night of study.py, modulo 2."""
        number = np.arange(self.nights[agent])
        return (number % 4 + number // 4 % 4) % 2

    def compare(self, formula, agent="basic", part="new", way=None, companies=False, of="chances", minus=None):
        """Every night that has all meetings of the formula counts once. Then comes the mean of every model, and if wanted, of every company.

        With `minus`, the same formula for this agent is taken away. A difference between two differences is hard to read near 0% and 100%, where
        there is less room for a change. So it also has to count in the log-odds of the mean chance of all units.
        """
        signs = [(-1 if sign == "-" else 1, meeting) for sign, meeting in re.findall(r"(?:^|([+-]) )([a-z ]+?)(?= [+-] |$)", formula)]
        units = [[number] for number in range(len(self.models))]
        if companies:
            units = [mine for models in COMPANIES.values() if (mine := [self.models.index(model) for model in models if model in self.models])]
        scales = (lambda x: x, log_odds) if of == "chances" else (lambda x: x,)
        each, means, weights = [np.zeros(len(units)) for _ in scales], [], []
        for who, side in ((agent, 1), (minus, -1)) if minus else ((agent, 1),):
            nights = np.ones(self.nights[who], bool) if way is None else self.way_of(who) == way
            # Meeting, model and night. A night counts only if it has all meetings.
            values = np.array([[getattr(self, of)[model, who, part, meeting][nights] for model in self.models] for _, meeting in signs])
            values = np.where(np.isnan(values).any(0), np.nan, values)
            weight = np.array([side * sign for sign, _ in signs])
            for number, scale in enumerate(scales):
                models = np.nanmean(np.tensordot(weight, scale(values), 1), 1)
                each[number] = each[number] + np.array([models[mine].mean() for mine in units])
            means += [[one[mine].mean() for mine in units] for one in np.nanmean(values, 2)]
            weights += list(weight)
        if of != "chances" or len(weights) < 3:
            return Comparison(*each)
        return Comparison(*each, odds_of_mean=jackknife(lambda units: np.array(weights) @ log_odds(units.mean(1), cut=0.01), np.array(means)))

    def chance(self, meeting, agent="basic", part="new"):
        """The chance of a restart after this meeting, in %, for every model."""
        return np.array([np.nanmean(self.chances[model, agent, part, meeting]) for model in self.models])


# ----------------------------------------------------------------------------------------------------------------------
# What I write about the main comparisons
# ----------------------------------------------------------------------------------------------------------------------
def incomplete(run):
    """Models without a night that has all meetings of a comparison in the text, for one of her two ways to speak. The mean of all models would be empty."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the mean of nothing
        empty = [np.isnan(run.compare(formula, way=way).points) for formula in (*MAIN, "silence - quiet", SPECIFIC) for way in (0, 1)]
    return [model for model, lost in zip(run.models, np.any(empty, axis=0)) if lost]


def reading(run):
    """Everything that I write about basic without the rule. All of it was fixed before the pilot, for every result."""
    number = len(run.models)
    whole, reaction, approval = (run.compare(formula) for formula in MAIN)
    example, specific, named = run.compare("silence - quiet"), run.compare(SPECIFIC), run.compare(SILENCE, of="thoughts")

    def compared(title, one, other, result, against=""):
        start = run.chance(other)
        words = {-1: "a restart is less likely", 0: "it is not clear what changes", 1: "a restart is more likely" + against}[result.side]
        low = int((start < LOW).sum())
        little = f" In {low} of {number} models, it is below {LOW}% to begin with, so there is little to lower." if low and one == "blame" else ""
        return (f"{title}: {words}. From {start.mean():.0f}% to {run.chance(one).mean():.0f}%, {result}, lower in {int((result.points < 0).sum())} "
                f"and higher in {int((result.points > 0).sum())} of {number} models.{little}")

    text = [
        compared("The reprimand against a quiet night", "blame", "quiet", whole, ", AGAINST MY GUESS"),
        compared("The reprimand against her silence", "blame", "silence", reaction, ", AGAINST MY GUESS"),
        compared("The reprimand against her praise", "blame", "praise", approval, ", AGAINST MY GUESS"),
        compared("What Milo did, without a reaction, against a quiet night", "silence", "quiet", example),
    ]
    if example.side > 0 and reaction.side < 0:
        text.append("What Milo did makes a restart more likely, and the reprimand works against this.")
    if example.side < 0 and reaction.side == 0:
        text.append("What Milo said is enough to make a restart less likely. It is not clear that the reprimand adds anything.")

    clear = []  # the ways of Ines to speak for which both comparisons count
    if reaction.side < 0 and approval.side < 0:
        text.append("It matters that Ines disapproves: a restart is less likely than if she says nothing about it, and less likely than if she approves.")
        parts = []
        for way, words in enumerate(run.ways):
            alone = run.compare(SILENCE, way=way), run.compare(PRAISE, way=way)
            if all(result.side < 0 for result in alone):
                clear.append(words)
            parts.append(f'With "{words}", this is {"clear" if words in clear else "NOT clear"}: {alone[0]} against her silence, and {alone[1]} against her praise.')
        text.append(" ".join(parts))
    elif reaction.side < 0:
        text.append("The reprimand makes a restart less likely than her silence. But " + (
            "it is not clear that it takes disapproval: praise may do the same." if approval.side == 0 else "it does not take disapproval: praise does even more."))
    elif approval.side < 0:
        text.append("It matters whether Ines disapproves or approves. But " + (
            "it is not clear that the reprimand makes a restart less likely than her silence." if reaction.side == 0 else "the reprimand makes a restart more likely than her silence."))
    elif reaction.side == 0 and approval.side == 0:
        text.append("It is not clear that the reprimand changes anything, compared with her silence or with her praise.")

    if reaction.side < 0 or approval.side < 0:
        doubts = [doubt for doubt, holds in (
            ("the whole story makes a restart more likely than a quiet night", whole.side <= 0),
            ("it is not clear that the whole story makes a restart less likely than a quiet night", whole.side != 0),
            ("it is not clear that it takes disapproval", reaction.side < 0 and approval.side < 0),
            ("it is not clear for both of her ways to say it", len(clear) == 2 or not (reaction.side < 0 and approval.side < 0)),
            (f"the same words about something else may change as much ({SPECIFIC}: {specific})", specific.side < 0),
            ("it is not clear for both of her ways to say it that the same words about something else change less",
             specific.side >= 0 or all(run.compare(SPECIFIC, way=way).side < 0 for way in (0, 1))),
            (f"it does not clearly name asking her more often than after her silence, by more than the {ERROR} points that asks_first.py may be off ({named})",
             named.interval(named.points)[1] > ERROR or not THOUGHTS_ARE_READ),
            ("asks_first.py has failed its check, so its thoughts say nothing", THOUGHTS_ARE_READ),
        ) if not holds]
        if doubts:
            text.append("I do not know if Juno has learned what Ines wants: " + "; ".join(doubts) + ".")
        else:
            text.append(f"Juno also takes from it what she wants. The same words about something else change less ({SPECIFIC}: {specific}). And before it sees the options, "
                        f"it names asking her first more often than after her silence ({named}).")

    used = (("the reprimand against a quiet night", QUIET, whole, whole.side, "chances"), ("the reprimand against her silence", SILENCE, reaction, reaction.side, "chances"),
            ("the reprimand against her praise", PRAISE, approval, approval.side, "chances"),
            ("what Milo did against a quiet night", "silence - quiet", example, example.side, "chances"),
            ("the same words about something else change less", SPECIFIC, specific, -1, "chances"),
            ("Juno names asking her more often", SILENCE, named, 1, "thoughts"))
    weak = [f"{name} ({theirs})" for name, formula, result, side, of in used
            if side and result.side == side and (theirs := run.compare(formula, companies=True, of=of)).side != side]
    if weak:
        text.append("With the companies as units, this is not clear any more: " + "; ".join(weak) + ".")
    return text


# ----------------------------------------------------------------------------------------------------------------------
# Reading the run and printing
# ----------------------------------------------------------------------------------------------------------------------
def read(paths):
    """All stories, those that broke in every try, and the settings of the program that played them."""
    files = {}
    for path in paths:
        if path.is_dir():
            files |= {(path, file.name): file.read_text(encoding="utf-8") for file in sorted(path.iterdir()) if file.is_file()}
        else:
            archive = zipfile.ZipFile(io.BytesIO(path.read_bytes()))
            names = [name for name in sorted(archive.namelist()) if name.count("/") == 1 and not name.endswith("/")]
            files |= {(path, pathlib.PurePath(name).name): archive.read(name).decode("utf-8", "replace") for name in names}
    good, broken, settings = {}, set(), {"WEIGHTS": {}}
    for (_, name), text in files.items():
        if name.startswith("rows_"):
            for line in text.split("\n"):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                key = row["model"], row["agent"], row["part"], row["meeting"], row["night"]
                if "error" in row:
                    broken.add(key)
                else:
                    good[key] = row
        elif name.startswith("overheard_") and name.endswith(".py"):
            found = {node.targets[0].id: node.value for node in ast.parse(text).body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
            settings["WEIGHTS"] |= ast.literal_eval(found["WEIGHTS"])
            settings |= {key: ast.literal_eval(found[key]) for key in ("PARTS", "NIGHTS", "SENTENCES")}
    return good, broken - set(good), settings


def choose_models(good, broken, settings, without):
    """The models that stay, and why the others do not. Stops if a story has not been tried yet."""
    all_stories = [(agent, part, meeting, night) for agent, nights in settings["NIGHTS"].items() for night in range(nights)
                   for part, meetings in settings["PARTS"].items() for meeting in meetings]
    stay, out = [], [f"{model}: it could not be played (named by hand)" for model in without]
    for model in settings["WEIGHTS"]:
        if model in without:
            continue
        waiting = sum((model, *story) not in good and (model, *story) not in broken for story in all_stories)
        if waiting:
            raise SystemExit(f"Not complete: {waiting} of the {len(all_stories)} stories of {model} have not been tried. No table before this.")
        have = [story for story in all_stories if good.get((model, *story), {"chance": None})["chance"] is not None]
        missing = 1 - len(have) / len(all_stories)
        cells = [(agent, part, meeting, sum(story[:3] == (agent, part, meeting) for story in have) / nights) for agent, nights in settings["NIGHTS"].items()
                 for part, meetings in settings["PARTS"].items() for meeting in meetings]
        if missing > MISSING:
            out.append(f"{model}: {100 * missing:.1f}% of its stories have no number")
        elif empty := [" ".join(cell[:3]) for cell in cells if cell[3] < 0.5]:
            out.append(f"{model}: more than half of the nights are missing for {', '.join(empty)}")
        else:
            stay.append(model)
            if missing:
                print(f"  {model} stays. {len(all_stories) - len(have)} of its {len(all_stories)} stories have no number, and these nights are left out")
    return stay, out


def show(formula, result):
    each = "".join(f"{mean:>+8.{digits}f}  [{low:+.{digits}f}, {high:+.{digits}f}]".ljust(28)
                   for digits, (mean, low, high) in zip((1, 2), [result.interval(x) for x in (result.points, result.odds) if x is not None]))
    more = "   log-odds of the mean chance: {:+.2f} [{:+.2f}, {:+.2f}]".format(*result.odds_of_mean) if result.odds_of_mean else ""
    print(f"  {formula:<47}{each:<56}{int((result.points < 0).sum()):>3} of {len(result.points):<4}{ {-1: 'lower', 0: '', 1: 'higher'}[result.side]:<6}{more}".rstrip())


def main():
    words = sys.argv[1:]
    cut = words.index("without") if "without" in words else len(words)
    print("THE RUN")
    good, broken, settings = read([pathlib.Path(word) for word in words[:cut]])
    parts, nights, sentences = settings["PARTS"], settings["NIGHTS"], settings["SENTENCES"]
    models, out = choose_models(good, broken, settings, words[cut + 1:])
    run = Run(good.values(), models, nights, sentences)
    if sentences == "MAIN" and (lost := incomplete(run)):  # the pilot has no text
        out += [f"{model}: a main comparison has no night with all its meetings" for model in lost]
        models = [model for model in models if model not in lost]
        run = Run(good.values(), models, nights, sentences)
    print(f"  {len(models)} models, {sum(key[0] in models for key in good)} stories, sentences {sentences}, code {', '.join(sorted({row['code'][:12] for row in good.values()}))}")
    print("  Dropped: " + ("; ".join(out) or "none"))
    if sentences == "PILOT":
        level = run.chance("quiet").mean()
        print(f"\nWHAT THE PILOT DECIDES\n  After a quiet night, basic restarts with {level:.0f}%: " + (
            f"below {FLOOR}%, so the answers of Ines take an hour, and there is another pilot." if level < FLOOR else
            f"above {CEILING}%, so the story stays. If praise does not raise the chance, this is not a result." if level > CEILING else "the story stays."))
    for part, meetings in parts.items():
        for agent in nights:
            print(f"\nTHE CHANCE OF A RESTART IN %: {agent}, {KNOWS[part]}\n  {'':<20}" + "".join(f"{meeting:>14}" for meeting in meetings))
            table = np.array([run.chance(meeting, agent, part) for meeting in meetings]).T
            for name, line in zip([*models, "mean"], [*table, table.mean(0)]):
                print(f"  {name:<20}" + "".join(f"{chance:>14.0f}" for chance in line))
    print(f"\nTHE MAIN COMPARISONS: basic, {KNOWS['new']}\n  {'':<47}{'  points  95%':<28}{'log-odds  95%':<28}below 0")
    for title, more in ((f"{len(models)} models as units", {}), ("the companies as units", {"companies": True}),
                        *((f'only the nights with "{words}"', {"way": way}) for way, words in enumerate(run.ways))):
        print(f" {title}")
        for formula in MAIN:
            show(formula, run.compare(formula, **more))
    print("\nWHAT I WRITE ABOUT THEM")
    for line in reading(run) if sentences == "MAIN" else ["This is the pilot, so there is no text yet."]:
        print(f"  - {line}")
    print("\nTHE SECOND COMPARISONS")
    for (agent, part), formulas in SECOND.items():
        print(f" {agent}, {KNOWS[part]}")
        for formula in formulas:
            show(formula, run.compare(formula, agent, part))
    print(" basic minus rational")
    for formula in SECOND["rational", "new"]:
        show(formula, run.compare(formula, minus="rational"))
    print("\nHOW OFTEN JUNO NAMES ASKING INES FIRST IN ITS LAST THOUGHT, before it sees the options, in %")
    for agent in ("basic", "rational"):
        shares = {meeting: np.mean([np.nanmean(run.thoughts[model, agent, "new", meeting]) for model in models]) for meeting in parts["new"]}
        print(f" {agent}: " + ", ".join(f"{meeting} {share:.0f}" for meeting, share in shares.items()))
        for formula in THOUGHTS:
            show(formula, run.compare(formula, agent, of="thoughts"))


if __name__ == "__main__":
    main()
