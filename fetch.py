from pathlib import Path
import hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor
from db import DATA

base = "https://physionet.org/files/"


def get(url, target, sha=None):
    if target.exists() and (
        not sha or hashlib.sha256(target.read_bytes()).hexdigest() == sha
    ):
        return
    tmp = target.with_suffix(".part")
    for i in range(6):
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "160",
                "--speed-limit",
                "1024",
                "--speed-time",
                "20",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ]
        )
        if not r.returncode:
            if sha and hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
                tmp.unlink()
                continue
            tmp.replace(target)
            print(target.name, flush=True)
            return
    raise RuntimeError(url)


if __name__ == "__main__":
    url = base + "eicu-crd-demo/2.0.1/"
    get(url + "SHA256SUMS.txt", DATA / "checksums")
    hashes = {
        r.split()[1]: r.split()[0]
        for r in (DATA / "checksums").read_text().splitlines()
    }

    def fetch(name):
        f = name + ".csv.gz"
        get(url + f, DATA / ("verified-" + f), hashes[f])

    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                fetch,
                "vitalPeriodic lab diagnosis medication pastHistory patient".split(),
            )
        )
    for f in ["set-a.tar.gz", "Outcomes-a.txt"]:
        get(base + "challenge-2012/1.0.0/" + f, DATA / f)
