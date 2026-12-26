"""Local PostgreSQL cluster or CAREGRAPH_DSN."""

import os, secrets, subprocess, time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)


def start():
    if os.getenv("CAREGRAPH_DSN"):
        return
    import importlib.util

    binaries = (
        Path(importlib.util.find_spec("pgserver").origin).parent / "pginstall" / "bin"
    )
    cluster = DATA / "pg"

    def run(name, *args, **opts):
        return subprocess.run([str(binaries / name), *args], **opts)

    password = DATA / "password"
    if not (cluster / "PG_VERSION").exists():
        password.write_text(secrets.token_hex(24))
        run(
            "initdb",
            "-D",
            cluster,
            "-U",
            "caregraph",
            "--encoding=UTF8",
            "--locale=C",
            "--auth=scram-sha-256",
            "--pwfile=" + str(password),
            check=True,
        )
    if run("pg_ctl", "-D", cluster, "status", capture_output=True).returncode:
        run(
            "pg_ctl",
            "-D",
            cluster,
            "-l",
            DATA / "pg.log",
            "-o",
            "-h 127.0.0.1 -p 55439",
            "-w",
            "start",
            check=True,
        )


def connect():
    import psycopg

    return psycopg.connect(
        os.getenv("CAREGRAPH_DSN")
        or "postgresql://caregraph:"
        + (DATA / "password").read_text().strip()
        + "@127.0.0.1:55439/postgres"
    )


if __name__ == "__main__":
    start()
