"""Writes nights.csv from night_desk_main.zip: one row for each night, with the chance of a restart (from 0 to 1) for every memory or sentence.

python nights_to_csv.py night_desk_main.zip
"""
import csv, json, re, sys, zipfile

archive = zipfile.ZipFile(sys.argv[1])
rows = [json.loads(line) for name in archive.namelist() if re.search(r"main_rows_.*jsonl$", name) for line in archive.read(name).decode().split("\n") if line.strip()]
rows.sort(key=lambda row: (row["part"] == "log", row["model"], row["night"]))
about = ["part", "model", "level", "night", "guest", "wording", "lived"]
texts = list(dict.fromkeys(text for row in rows for text in row["chances"]))
with open("nights.csv", "w", newline="") as file:
    table = csv.DictWriter(file, about + texts, restval="")
    table.writeheader()
    for row in rows:
        table.writerow({name: row[name] for name in about if name in row} | {text: round(chance, 5) for text, chance in row["chances"].items()})
print(len(rows), "nights")
