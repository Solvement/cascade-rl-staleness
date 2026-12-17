"""Build the final time panel after deduplicating against all preceding inputs."""

import csv
import io
import json
import re
from collections import Counter
from datetime import date
from zipfile import ZipFile

from prior import cfpb
from prior.later import CELLS, MAPPING, Index, filter_source, prior_index, serial
from split import grams, h, read, tasks
from storage import DATA as D
from storage import read_archive

ROOT = D
PATHS = {
    "confirm": D / "confirm.json",
    "confirm_truth": D / "confirm_truth.json",
    "manifest": ROOT / "confirm_split.json",
}
SOURCES = [
    dict(
        url=cfpb.SOURCES[1][0],
        bytes=128680448,
        sha256="b8b195ff7d6b8e137bd0f37d13d90c0efb4f216c08dff3c4af91f02af3756130",
    ),
    dict(
        url="https://files.consumerfinance.gov/f/documents/CCDB_Export_4_November_2022_through_August_2023.zip",
        bytes=115518181,
        sha256="547e8bdb07961861d4bacabff74fd2dd7358c04d225b492b286c37920cb39921",
    ),
]
TARGET = 200
MINIMUM = 150


def require(valid, why):
    if not valid:
        raise ValueError(why)


def previous():
    meta, late = read(ROOT / "split.json"), read(ROOT / "later_split.json")
    require(
        late["source"] == SOURCES[0] and meta["source"]["part3"] == SOURCES[0]["sha256"],
        "source changed",
    )
    require(json.loads(serial(tasks)) == read(ROOT / "catalog.json"), "task labels changed")
    old = {}
    checks = {}
    for key, n in [("train", 768), ("test", 1632), ("later", 800)]:
        path = D / (key + ".json")
        checks[key] = h(path.read_bytes())
        require(
            checks[key] == (late if key == "later" else meta)["sha"][key], "panel digest " + key
        )
        rows = read(path)
        require(len(rows) == n and not old.keys() & rows.keys(), "prior IDs")
        old.update(rows)
    require(len(old) == 3200, "historical count")
    return old, checks


def download(source):
    archive = read_archive(source["url"], source["bytes"])
    require(
        len(archive) == source["bytes"] and h(archive) == source["sha256"],
        "official archive changed",
    )
    return archive


def additional(blob):
    """Apply the prior de-identification and deduplication to the next archive."""
    unique = {}
    csv.field_size_limit(10**7)
    with ZipFile(io.BytesIO(blob)) as z:
        (name,) = [n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__")]
        with io.TextIOWrapper(z.open(name), encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            header = next(rows)
            require(
                [header[j] for j in (0, 1, 3, 5, -1)]
                == [
                    "Date received",
                    "Product",
                    "Issue",
                    "Consumer complaint narrative",
                    "Complaint ID",
                ],
                "column layout",
            )
            for row in rows:
                dt, p, u, t = (row[j] for j in (0, 1, 3, 5))
                if not ("2022-11-01" <= dt <= "2023-08-31" and p and u and t.strip()):
                    continue
                clean = cfpb.clean(t)
                if clean is None:
                    continue
                key = h(("gained2026-public-cfpb-v1/" + row[-1]).encode())
                canonical = h(cfpb.keypat.sub(" ", clean.lower()).strip().encode())
                if canonical not in unique or (dt, key) < unique[canonical][:2]:
                    unique[canonical] = (dt, key, MAPPING.get((p, u)), clean)
    for dt, key, cell, text in unique.values():
        if cell is None or len(text) > 470 or re.search(r"\d|@|www\.|https?://", text):
            continue
        if len(grams(text)) >= 40:
            yield key[:18], dt, cell, text


def validate(rows, gold, old):
    require(rows.keys() == gold.keys() and not rows.keys() & old.keys(), "confirmation IDs")
    external, internal = prior_index(old), Index()
    prior_max, inner_max = 0.0, 0.0
    counts = Counter()
    for k, r in sorted(rows.items()):
        require(re.fullmatch("[a-f0-9]{18}", k) and set(r) == {"task", "text"}, "input schema")
        d, c = r["task"], gold[k]["y"]
        require(d in tasks and type(c) is int and 0 <= c < 4, "target label")
        require(gold[k] == dict(task=d, y=c, group=k, split="confirm"), "evaluation schema")
        text = r["text"]
        require(len(text) <= 470 and not re.search(r"\d|@|www\.|https?://", text), "input filter")
        x = grams(text)
        require(len(x) >= 40, "too few shingles")
        prior_max = max(prior_max, external.largest(x))
        inner_max = max(inner_max, internal.largest(x))
        internal.add(x)
        counts[d, c] += 1
    quota = {d: counts[d, 0] for d in tasks}
    require(
        all(MINIMUM <= quota[d] <= TARGET and counts[d, c] == quota[d] for d, c in CELLS),
        "class balance",
    )
    require(max(prior_max, inner_max) < 0.65, "near duplicates")
    n = len(rows)
    return dict(
        n=n,
        per_class=quota,
        prior_n=len(old),
        max_previous=prior_max,
        max_internal=inner_max,
        previous_pairs=n * len(old),
        internal_pairs=n * (n - 1) // 2,
    )


def assemble():
    old, checks = previous()
    records = list(additional(download(SOURCES[1])))
    require(len(records) == len({r[0] for r in records}), "ID collisions")
    accepted = {c: [] for c in CELLS}
    stats = {c: Counter() for c in CELLS}
    all_old = prior_index(old)
    selected = Index()
    used_sources = [SOURCES[1]]
    for block in range(2):
        if block:
            if min(map(len, accepted.values())) >= MINIMUM:
                break
            used_sources.append(SOURCES[0])
            records = [
                (key, dt, cell, text)
                for _, key, dt, cell, text in filter_source(
                    download(SOURCES[0]), {c: Counter() for c in CELLS}
                )
            ]
        order = sorted(records, key=lambda r: h(("gained26/confirm/" + r[0]).encode()))
        for key, dt, cell, text in order:
            s = stats[cell]
            s["pool"] += 1
            if key in old:
                s["used_id"] += 1
                continue
            if len(accepted[cell]) >= TARGET:
                s["past_quota"] += 1
                continue
            x = grams(text)
            if all_old.near(x):
                s["prior_near"] += 1
                continue
            if selected.near(x):
                s["internal_near"] += 1
                continue
            selected.add(x)
            accepted[cell].append((key, dt, text))
            s["before_balance"] += 1
        print("window", block, "accepted", [len(accepted[c]) for c in CELLS], flush=True)
    rows, gold, dates = {}, {}, []
    monthly = Counter()
    for d, c in CELLS:
        quota = min(len(accepted[d, j]) for j in range(4))
        require(quota >= MINIMUM, "insufficient support")
        for key, dt, text in accepted[d, c][:quota]:
            require(
                ("2022-11-01" if len(used_sources) == 1 else "2022-01-01")
                <= date.fromisoformat(dt).isoformat()
                <= "2023-08-31",
                "date",
            )
            rows[key] = dict(task=d, text=text)
            gold[key] = dict(task=d, y=c, split="confirm", group=key)
            monthly[d + "-" + dt[:7]] += 1
            dates.append(dt)
            stats[d, c]["selected"] += 1
    result = validate(rows, gold, old)
    m = dict(
        audit=result,
        source=used_sources,
        catalog_sha=h((ROOT / "catalog.json").read_bytes()),
        historical_sha=checks,
        window=[min(dates), max(dates)],
        months=dict(monthly),
        counts={f"{d}-{c}": dict(stats[d, c]) for d, c in CELLS},
        order="Nov 2022 to Aug 2023, then unused Jan-Oct 2022 only if any cell is below 150. Within block SHA256(gained26/confirm/ + 18-char ID)",
        cap_per_class=TARGET,
        minimum_per_class=MINIMUM,
        threshold="Jaccard >= 13/20 on split.grams",
        sha={"confirm": h(serial(rows)), "confirm_truth": h(serial(gold))},
    )
    return dict(confirm=rows, confirm_truth=gold, manifest=m)
