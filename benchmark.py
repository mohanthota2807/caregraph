"""Independent PhysioNet 2012 Set A mortality and length-of-stay benchmark."""

import csv, json, tarfile, io
import numpy as np
from db import DATA
import xgboost as xgb
from scipy.stats import rankdata


def metrics(y, p):
    n = int(y.sum())
    return dict(
        positives=n,
        n=len(y),
        brier=round(float(np.mean((y - p) ** 2)), 5),
        auroc=(
            round(
                float(
                    (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
                ),
                4,
            )
            if 0 < n < len(y)
            else None
        ),
    )


def benchmark():
    outcomes = {
        r["RecordID"]: r for r in csv.DictReader((DATA / "Outcomes-a.txt").open())
    }
    keys = "Age HR Temp RespRate SysABP DiasABP MAP SaO2 WBC Glucose Creatinine Lactate BUN Urine HCT Platelets GCS MechVent".split()
    X = []
    Y = []
    with tarfile.open(DATA / "set-a.tar.gz") as archive:
        for member in archive:
            rid = member.name.split("/")[-1].split(".")[0]
            if rid not in outcomes:
                continue
            rec = {k: [] for k in keys}
            for t, k, v in list(
                csv.reader(io.TextIOWrapper(archive.extractfile(member)))
            )[1:]:
                if t <= "24:00" and k in rec and float(v) >= 0:
                    rec[k].append(float(v))
            o = outcomes[rid]
            if int(o["Length_of_stay"]) < 1:
                continue
            X.append(
                [
                    v
                    for a in rec.values()
                    for v in ([min(a), max(a), a[-1]] if a else [np.nan] * 3)
                ]
            )
            Y.append([int(o["In-hospital_death"]), int(o["Length_of_stay"]) > 7])
    idx = np.random.default_rng(17).permutation(len(X))
    X = np.array(X)[idx]
    Y = np.array(Y)[idx]
    n = len(X) * 4 // 5
    result = {}
    for j, key in enumerate(["Hospital death", "Hospital stay >7 days"]):
        model = xgb.train(
            dict(objective="binary:logistic", max_depth=4, eta=0.09, nthread=3),
            xgb.DMatrix(X[:n], label=Y[:n, j]),
            55,
        )
        model.save_model(DATA / f"benchmark{j}.ubj")
        result[key] = metrics(Y[n:, j], model.inplace_predict(X[n:]))
    (DATA / "benchmark.json").write_text(json.dumps(result))
    print(result)


if __name__ == "__main__":
    benchmark()
