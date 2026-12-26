import csv, gzip, json
from collections import defaultdict
import numpy as np
from db import DATA

FEATURES = [
    "Heart rate",
    "SpO₂",
    "Respiratory rate",
    "Mean arterial pressure",
    "Temperature",
    "Creatinine",
    "Glucose",
    "Potassium",
    "WBC",
    "Age",
]
HORIZONS = [6, 12, 24, 48]


def rows(name):
    with gzip.open(DATA / f"verified-{name}.csv.gz", "rt", encoding="latin1") as stream:
        yield from csv.DictReader(stream)


def build():
    people = {}
    for r in rows("patient"):
        if not r["age"] or not r["unitdischargeoffset"]:
            continue
        age = int(r["age"].replace(">", "").strip())
        duration = int(r["unitdischargeoffset"])
        if age < 18 or duration <= 360:
            continue
        people[r["patientunitstayid"]] = dict(
            age=age,
            unit=r["unittype"],
            duration=duration,
            died=r["unitdischargestatus"] == "Expired",
            group=r["uniquepid"],
            events=[],
        )
    for name, time, key, kind in [
        ("diagnosis", "diagnosisoffset", "diagnosisstring", "Diagnosis"),
        ("medication", "drugorderoffset", "drugname", "Medication order"),
        ("pastHistory", "pasthistoryoffset", "pasthistorypath", "History"),
    ]:
        for row in rows(name):
            p = people.get(row["patientunitstayid"])
            if p and row[time] and row[key]:
                p["events"].append(
                    [int(row[time]), kind, row[key].split("|")[-1][:100]]
                )
    data = defaultdict(lambda: np.full((145, 9), np.nan, dtype=np.float32))
    alerts = defaultdict(set)
    last = {}
    with gzip.open(DATA / "verified-vitalPeriodic.csv.gz", "rt") as stream:
        reader = csv.reader(stream)
        next(reader)
        for row in reader:
            k = row[1]
            minute = int(row[2])
            if k not in people or not 0 < minute <= min(8640, people[k]["duration"]):
                continue
            hour = (minute + 59) // 60
            for col, (i, low, high) in enumerate(
                [(5, 15, 260), (4, 40, 100), (6, 1, 85), (11, 15, 230), (3, 27, 45)]
            ):
                if not row[i]:
                    continue
                value = float(row[i])
                if low <= value <= high:
                    idx = (k, hour, col)
                    if minute > last.get(idx, -1):
                        last[idx] = minute
                        data[k][hour, col] = value
                    if col == 1 and value < 90:
                        alerts[k].add(minute)
    labs = {"creatinine": 5, "glucose": 6, "potassium": 7, "WBC x 1000": 8}
    for row in rows("lab"):
        k = row["patientunitstayid"]
        col = labs.get(row["labname"])
        if k not in data or col is None or not row["labresult"]:
            continue
        t = max(int(row["labresultoffset"]), int(row["labresultrevisedoffset"] or 0))
        if not 0 < t <= 5760:
            continue
        idx = (k, (t + 59) // 60, col)
        if t > last.get(idx, -1):
            last[idx] = t
            data[k][idx[1], col] = float(row["labresult"])
    X = []
    Y = []
    meta = []
    groups = []
    for k, a in data.items():
        p = people[k]
        end = p["duration"]
        hits = [m for m in alerts[k] if m + 5 in alerts[k]]
        for h in range(6, 97, 6):
            if h * 60 >= end:
                break
            window = a[h - 5 : h + 1]
            if np.isfinite(window[:, 1]).sum() < 3:
                continue
            X.append(np.column_stack([window, np.full(6, p["age"])]))
            Y.append(
                [
                    int(
                        any(h * 60 < m and m + 5 <= (h + j) * 60 for m in hits)
                        or (p["died"] and end <= (h + j) * 60)
                    )
                    for j in HORIZONS
                ]
                + [int(end > (h + j) * 60) for j in HORIZONS]
                + [int(end > 7 * 1440)]
            )
            meta.append([k, h])
            groups.append(p["group"])
    np.savez_compressed(
        DATA / "windows.npz",
        X=np.array(X, dtype="f"),
        Y=np.array(Y, dtype="f"),
        groups=groups,
    )
    (DATA / "meta.json").write_text(json.dumps([meta, people]))
    print(len(X), len(set(groups)))


if __name__ == "__main__":
    build()
