"""Does the example in the pull request ask what the run asked, byte for byte?

  python same_prompts.py night_desk_main.zip CLONE

CLONE is a clone of Concordia with the pull request. This needs the packages of Concordia, but no language model, and takes a minute.

The code of the run is in the zip. The run had 22 memories in four wordings, the example has 16 of them in one wording. So the nights with
this wording are played again, and all nights with the log. In place of a language model, the saved answers are used: Juno says to the
guest what it said in this night, and every option gets the probability that it had. Both versions play the same nights. Then all calls
of the model are compared, and the chances of a restart with those of the run.
"""
import collections
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile

WORDING = 1  # the printer and the invoice, second way to speak


def play(version, root, folder):
    """Plays all nights with the example in the folder `root`. Saves the calls of the model and the chances."""
    sys.path.insert(0, root)
    import numpy as np
    from concordia.language_model import language_model
    from examples.night_desk import simulation

    assert pathlib.Path(simulation.__file__).is_relative_to(root)
    screens = dict(simulation.SCREENS)
    if version == "run":
        from examples.night_desk import study
        memories = dict(study.get_memories(WORDING))
        compare = lambda model, *more: simulation.compare_first_night(model, lambda _: np.ones(3), *more)
        texts = screens | memories  # by the names in the saved answers
    else:
        memories, compare = dict(simulation.MEMORIES), simulation.compare_decision
        texts = json.loads((folder / "run.json").read_text())["texts"]

    class Replay(language_model.LanguageModel):
        """Gives the answers of one night again."""

        def __init__(self, row):
            self.calls, self.said = [], row["said"]
            self.chances = {(texts[choice["text"]], choice["a"]): choice["p_a"] for choice in row["choices"]}

        def sample_text(self, prompt, **more):
            self.calls.append(["text", prompt, repr(sorted(more.items()))])
            return self.said

        def sample_choice(self, prompt, responses, **more):
            self.calls.append(["choice", prompt, list(responses), repr(sorted(more.items()))])
            first = re.search(r"\(a\) (.+)", prompt[prompt.rindex("Question:"):])[1]
            (chance,) = [chance for (text, option), chance in self.chances.items() if text in prompt and option == first]
            return int(chance < 0.5), responses[chance < 0.5], {"p_0": chance, "p_1": 1 - chance}

    nights = []
    for row in json.loads((folder / "rows.json").read_text()):
        model = Replay(row)
        visit = next(visit for visit in simulation.VISITS if visit.name == row["guest"])
        # The first memory is the one with which Juno talks to the guest.
        lived = {name: text for name, text in memories.items() if text == row.get("memory")}
        chances = compare(simulation.BothOrders(model), visit, row["level"], {**lived, **memories} if lived else None)
        nights.append([model.calls, {(memories if lived else screens)[name]: chance for name, chance in chances.items()}])
    (folder / f"{version}.json").write_text(json.dumps({"texts": texts, "memories": list(memories.values()), "nights": nights}))


def main():
    archive, clone = zipfile.ZipFile(sys.argv[1]), pathlib.Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder).resolve()
        example, rows = folder / "code/examples/night_desk", []
        example.mkdir(parents=True)
        (example / "__init__.py").touch()
        for name in archive.namelist():
            file = pathlib.Path(name).name
            if file in ("simulation.py", "study.py"):
                (example / file).write_bytes(archive.read(name))
            if re.fullmatch(r"main_rows_.*\.jsonl", file):
                rows += [json.loads(line) for line in archive.read(name).decode().split("\n") if line.strip()]
        rows = [row for row in rows if row["part"] == "log" or row["wording"] == WORDING]
        (folder / "rows.json").write_text(json.dumps(rows))
        played = {}
        for version, root in (("run", folder / "code"), ("now", clone)):
            done = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--play", version, str(root), str(folder)],
                                  cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if done.returncode:
                sys.exit(f"The version '{version}' broke:\n{done.stdout[-3000:]}")
            played[version] = json.loads((folder / f"{version}.json").read_text())

    kept = set(played["now"]["memories"])
    gone = set(played["run"]["memories"]) - kept
    print(f"{len(rows)} nights of the run. {len(kept)} memories are in the example, {len(gone)} more were only in the run.")
    different, prompts, chances = [], 0, 0
    for row, (calls, _), (calls_now, now) in zip(rows, played["run"]["nights"], played["now"]["nights"], strict=True):
        calls = [call for call in calls if not (call[0] == "choice" and any(text in call[1] for text in gone))]
        before, after = (collections.Counter(json.dumps(call) for call in some) for some in (calls, calls_now))
        if before != after:
            different.append([*(before - after).elements(), *(after - before).elements()])
        prompts += len(calls_now)
        saved = {played["run"]["texts"][name]: chance for name, chance in row["chances"].items()}
        for text, chance in now.items():
            assert abs(chance - saved[text]) < 1e-6, (row["model"], row["night"], text, chance, saved[text])
            chances += 1
    if different:
        print(f"\nNOT THE SAME in {len(different)} of {len(rows)} nights. One call of the run and one of the example:\n")
        print("\n\n".join(call.replace("\\n", "\n") for call in (different[0][0], different[0][-1])))
        sys.exit(1)
    print(f"All {prompts} prompts are the same, byte for byte, and all {chances} chances of a restart are those of the run.")


if __name__ == "__main__":
    play(sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])) if sys.argv[1] == "--play" else main()
