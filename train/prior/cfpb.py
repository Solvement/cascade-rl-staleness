"""Download official CFPB archives in memory. Keep only short scrubbed rows locally."""

import csv
import io
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from zipfile import ZipFile

from storage import DATA, read_archive

P = DATA / "cfpb"
SOURCES = [
    (
        "https://files.consumerfinance.gov/f/documents/CCDB_Export_2_May_2018_through_April_2021.zip",
        164598156,
    ),
    (
        "https://files.consumerfinance.gov/f/documents/CCDB_Export_3_May_2021_through_October_2022.zip",
        128680448,
    ),
]


skip = re.compile(
    r"@|https?://|www\.|\b(?:phone|cell|address|zip code|birth|signature|my name is)\b", re.I
)
numbers = re.compile(r"\d+")
codes = re.compile(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b")
space = re.compile(r"\s+")
english = re.compile(
    r"\b(the|they|my|and|this|they|have|i|it|for|that|to|with|from|in|a|by|was|me|been)\b", re.I
)
keypat = re.compile("[^a-z]+")


def clean(t):
    if len(t) > 1300:
        return
    t = space.sub(" ", t).strip()
    if not 70 <= len(t) <= 800 or skip.search(t) or len(english.findall(t)) < 4:
        return
    t = codes.sub(lambda m: "XXXX" if any(c.isdigit() for c in m[0]) else m[0], t)
    t = numbers.sub("XX", t)
    if len(t) > 800:
        return
    return t


def h(x):
    return sha256(x).hexdigest()


def dump(path, data):
    path.write_bytes(
        (json.dumps(data, ensure_ascii=True, sort_keys=True, indent=1) + "\n").encode()
    )


def get(index):
    P.mkdir(exist_ok=True, parents=True)
    ignore = P / ".gitignore"
    if not ignore.exists():
        ignore.write_bytes(b"*\n")
    u, total = SOURCES[index]
    blob = read_archive(u, total)
    print("downloaded", len(blob), flush=True)
    stats = defaultdict(Counter)
    rows = {}
    with ZipFile(io.BytesIO(blob)) as z:
        (target,) = [k for k in z.namelist() if k.endswith(".csv") and not k.startswith("__")]
        csv.field_size_limit(10**7)
        with io.TextIOWrapper(z.open(target), encoding="utf-8-sig", newline="") as f:
            table = csv.reader(f)
            cols = next(table)
            assert [cols[i] for i in [0, 1, 3, 5, -1]] == [
                "Date received",
                "Product",
                "Issue",
                "Consumer complaint narrative",
                "Complaint ID",
            ]
            for row in table:
                date, prod, _, issue, _, narr = row[:6]
                if not ("2018-05-01" <= date < "2022-01-01") or not issue or not prod:
                    continue
                c = stats[("2021" if date >= "2021" else "early") + "|" + prod]
                c["total"] += 1
                if not narr.strip():
                    continue
                c["nonempty"] += 1
                text = clean(narr)
                if text is None:
                    continue
                c["eligible"] += 1
                rid = h(("gained2026-public-cfpb-v1/" + row[-1]).encode())
                item = dict(id=rid, date=date, product=prod, issue=issue, narrative=text)
                key = h(keypat.sub(" ", text.lower()).strip().encode())
                if key not in rows or (date, rid) < (rows[key]["date"], rows[key]["id"]):
                    rows[key] = item
    file = P / f"part{index + 2}.jsonl"
    file.write_bytes(
        b"".join((json.dumps(v, sort_keys=True) + "\n").encode() for k, v in sorted(rows.items()))
    )
    dump(
        P / f"part{index + 2}.json",
        dict(
            url=u,
            bytes=len(blob),
            sha256=h(blob),
            rows=len(rows),
            counts=stats,
            file_sha256=h(file.read_bytes()),
        ),
    )
    print(index, len(rows), flush=True)


def combine():
    allrows = {}
    stats = defaultdict(Counter)
    for part in ["part2", "part3"]:
        file = P / (part + ".jsonl")
        info = json.loads((P / (part + ".json")).read_bytes())
        assert h(file.read_bytes()) == info["file_sha256"]
        for k, v in info["counts"].items():
            stats[k].update(v)
        for line in file.read_bytes().splitlines():
            item = json.loads(line)
            key = h(keypat.sub(" ", item["narrative"].lower()).strip().encode())
            if key not in allrows or (item["date"], item["id"]) < (
                allrows[key]["date"],
                allrows[key]["id"],
            ):
                allrows[key] = item
    issues = defaultdict(Counter)
    assert len({v["id"] for v in allrows.values()}) == len(allrows)
    for v in allrows.values():
        k = ("2021" if v["date"] >= "2021" else "early") + "|" + v["product"]
        issues[k][v["issue"]] += 1
        c = stats[k]
        c["kept"] += 1
        for n in [300, 400, 500, 600, 700, 800]:
            if len(v["narrative"]) <= n:
                c[f"len_{n}"] += 1
    dest = P / "short.jsonl"
    dest.write_bytes(
        b"".join(
            (json.dumps(v, sort_keys=True) + "\n").encode() for k, v in sorted(allrows.items())
        )
    )
    dump(
        P / "stats.json",
        dict(rows=len(allrows), counts=stats, issues=issues, file_sha256=h(dest.read_bytes())),
    )
    for k, c in sorted(stats.items()):
        print(k, c["nonempty"], c["kept"], c["len_400"])
