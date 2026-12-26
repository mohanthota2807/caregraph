from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field, ConfigDict
from psycopg.types.json import Jsonb
from pathlib import Path
from typing import Literal
import math, json
from db import connect, DATA, start
from cohort import FEATURES, HORIZONS
from itertools import product
import networkx as nx

app = FastAPI(title="CareGraph Research API")
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/stays")
def stays():
    with connect() as db:
        rows = db.execute(
            """SELECT id,body->>'unit',body->'age',
        (select jsonb_agg(jsonb_build_object('hour',f->'hour','risk',f->'risk','low',f->'low','high',f->'high'))
        from jsonb_array_elements(body->'frames') f) from cg_stay order by id"""
        ).fetchall()
    return [dict(id=k, unit=u, age=a, frames=f) for k, u, a, f in rows]


@app.get("/api/stays/{key}")
def detail(key: int):
    with connect() as db:
        row = db.execute("select body from cg_stay where id=%s", (key,)).fetchone()
    if not row:
        raise HTTPException(404, "Stay unavailable")
    body = row[0]
    for frame in body["frames"]:
        graph = nx.DiGraph()
        root = f"Stay {key}"
        for kind, items in frame["context"].items():
            for item in items:
                graph.add_edge(root, item, kind=kind)
        for i, name in enumerate(FEATURES[:9]):
            vals = [r[i] for r in frame["obs"] if r[i] != None]
            if vals:
                graph.add_edge(root, name, kind=f"Last observed · {vals[-1]}")
        graph.add_edge(root, "ICU occupancy", kind="Modeled resource")
        graph.add_edge(root, "Low SpO₂ or ICU death", kind="Modeled event")
        frame["edges"] = [[a, d["kind"], b] for a, b, d in graph.edges(data=True)]
    return body


@app.get("/api/metrics")
def metrics():
    return json.loads((DATA / "metrics.json").read_text())


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arrivals: int = Field(10, ge=0, le=60)
    reduction: int = Field(15, ge=0, le=75)
    defer: int = Field(0, ge=0, le=6)
    discharge: int = Field(0, ge=0, le=25)
    reserve: int = Field(5, ge=0, le=25)
    hour: Literal[6, 12, 18, 24, 30, 36, 42, 48] = 6
    capacity: list[int] = Field(
        default_factory=lambda: [24, 100, 18, 54, 16, 9], min_length=6, max_length=6
    )


def simulate(s, frames):
    if any(c < 1 or c > 500 for c in s.capacity):
        raise HTTPException(422, "Capacity outside 1–500")
    result = []
    for i, h in enumerate(HORIZONS):
        t = h / 24

        def load(kind, arrivals, defer, out):
            remain = sum(f[kind][i + 4] for f in frames)
            event = sum(f[kind][i] for f in frames)
            elective = max(0, round(6 * t) - defer)
            icu = math.ceil(remain + 6 * t + arrivals * 0.25)
            ward = math.ceil(
                78 + len(frames) - remain + 3 * t + elective - out + arrivals * 0.35
            )
            ed = math.ceil(9 + t + arrivals * 0.4)
            return [
                icu,
                ward,
                ed,
                math.ceil(icu * 0.85 + ward * 0.22 + ed * 0.5 + event * 0.5),
                math.ceil(icu * 0.35 + event * 0.25),
                math.ceil(3 * t + elective * 0.6 + arrivals * 0.08),
            ]

        caps = s.capacity.copy()
        caps[0] = caps[0] * (100 - s.reduction) // 100

        def option(k, n, b):
            limit = [c * (100 - s.reserve) // 100 for c in caps]
            limit[3] += n
            limit[1] -= b
            limit[2] += b
            need = load("risk", s.arrivals, s.defer + k, s.discharge)
            gaps = [max(0, x - y) for x, y in zip(need, limit)]
            cost = (
                sum(x * y for x, y in zip(gaps, [12, 3, 7, 6, 10, 5]))
                + 2 * k
                + 2 * n
                + 2 * b
            )
            return dict(
                need=need,
                limit=limit,
                gaps=gaps,
                cost=cost,
                delay=k,
                nurses=n,
                bays=b,
                covered=[min(x, y) for x, y in zip(need, limit)],
            )

        before = option(0, 0, 0)
        best = min(
            (
                option(*a)
                for a in product(
                    range(max(0, round(6 * t) - s.defer) + 1),
                    range(7),
                    range(min(3, before["limit"][1]) + 1),
                )
            ),
            key=lambda z: z["cost"],
        )
        band = [
            load(kind, s.arrivals, s.defer + best["delay"], s.discharge)
            for kind in ("low", "high")
        ]
        result.append(
            dict(
                hour=h, base=load("risk", 0, 0, 0), before=before, best=best, band=band
            )
        )
    return dict(inputs=s.model_dump(), cohort=len(frames), results=result)


@app.post("/api/simulate")
def run(s: Scenario, save: bool = False):
    with connect() as db:
        rows = db.execute(
            """SELECT id,f FROM cg_stay CROSS JOIN LATERAL jsonb_array_elements(body->'frames') f
        WHERE (f->>'hour')::int=%s ORDER BY id LIMIT 20""",
            (s.hour,),
        ).fetchall()
        if not rows:
            raise HTTPException(422, "No observations at this hour")
        result = simulate(s, [f for _, f in rows])
        result["ids"] = [k for k, _ in rows]
        if save:
            result["id"] = db.execute(
                "insert into cg_run(body) values(%s) returning id", (Jsonb(result),)
            ).fetchone()[0]
        return result


@app.get("/api/runs")
def history():
    with connect() as db:
        return [
            dict(id=k, created=t, **body)
            for k, t, body in db.execute(
                "select id,created,body from cg_run order by id desc limit 30"
            )
        ]


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hr: float | None = Field(None, ge=15, le=260)
    oxygen: float | None = Field(None, ge=40, le=100)
    breaths: float | None = Field(None, ge=1, le=85)
    pressure: float | None = Field(None, ge=15, le=230)


@app.post("/api/stays/{key}/score/{hour}")
def rescore(key: int, hour: int, edit: Edit):
    from inference import score

    stay = detail(key)
    for frame in stay["frames"]:
        if frame["hour"] == hour:
            return score(
                frame, stay["age"], [edit.hr, edit.oxygen, edit.breaths, edit.pressure]
            )
    raise HTTPException(404, "Missing time window")


if __name__ == "__main__":
    import uvicorn

    start()
    uvicorn.run(app, host="127.0.0.1", port=8787)
