"""Build the 2022 bridge panel before sampling the final test set."""

import csv
import io
import json
import re
from collections import Counter, defaultdict
from datetime import date
from zipfile import ZipFile

from split import grams, h, read, tasks
from storage import DATA as D

from prior import cfpb

R = D
EXPECTED = "b8b195ff7d6b8e137bd0f37d13d90c0efb4f216c08dff3c4af91f02af3756130"
SOURCE, SIZE = cfpb.SOURCES[1]
MAPPING = {(p, u): (task, y) for task, (p, issues) in tasks.items() for y, u in enumerate(issues)}
CELLS = [(d, c) for d in ("a", "b") for c in range(4)]
FIRST, LAST = "2022-01-01", "2022-10-31"
FILES = {
    "later": D / "later.json",
    "later_truth": D / "later_truth.json",
    "meta": R / "later_split.json",
}


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def serial(doc):
    return (json.dumps(doc, sort_keys=True, ensure_ascii=True, indent=1) + "\n").encode()


def historical():
    meta = read(R / "split.json")
    require(meta["source"]["part3"] == EXPECTED, "archive has changed")
    require(json.loads(serial(tasks)) == read(R / "catalog.json"), "catalog mismatch")
    rows = {}
    for k in ["train", "test"]:
        p = D / (k + ".json")
        require(h(p.read_bytes()) == meta["sha"][k], "original panel mismatch")
        items = read(p)
        require(not rows.keys() & items.keys(), "old ID overlap")
        rows.update(items)
    require(len(rows) == 2400, "old row count")
    return rows


class Index:
    def __init__(self):
        self.posts = defaultdict(list)
        self.sizes = []

    def add(self, x):
        j = len(self.sizes)
        for gram in x:
            self.posts[gram].append(j)
        self.sizes.append(len(x))

    def scores(self, x):
        counts = Counter(j for g in x for j in self.posts.get(g, ()))
        # J >= 13/20 iff 33 times intersection >= 13 times the sum of set sizes.
        return ((v, len(x) + self.sizes[k] - v) for k, v in counts.items())

    def near(self, x):
        return any(20 * n >= 13 * d for n, d in self.scores(x))

    def largest(self, x):
        return max((n / d for n, d in self.scores(x)), default=0.0)


def prior_index(rows):
    idx = Index()
    for r in rows.values():
        idx.add(grams(r["text"]))
    return idx


def filter_source(blob, stats):
    require(len(blob) == SIZE and h(blob) == EXPECTED, "archive mismatch")
    unique = {}
    csv.field_size_limit(10**7)
    with ZipFile(io.BytesIO(blob)) as z:
        (name,) = [k for k in z.namelist() if k.endswith(".csv") and not k.startswith("__")]
        with io.TextIOWrapper(z.open(name), encoding="utf-8-sig", newline="") as f:
            table = csv.reader(f)
            fields = next(table)
            require(
                [fields[i] for i in [0, 1, 3, 5, -1]]
                == [
                    "Date received",
                    "Product",
                    "Issue",
                    "Consumer complaint narrative",
                    "Complaint ID",
                ],
                "source columns changed",
            )
            for row in table:
                dt, prod, _, issue, _, narr = row[:6]
                if not FIRST <= dt <= LAST or not prod or not issue:
                    continue
                cell = MAPPING.get((prod, issue))
                if cell is not None:
                    stats[cell]["total"] += 1
                if not narr.strip():
                    continue
                if cell is not None:
                    stats[cell]["nonempty"] += 1
                text = cfpb.clean(narr)
                if text is None:
                    continue
                if cell is not None:
                    stats[cell]["cleaned"] += 1
                uid = h(("gained2026-public-cfpb-v1/" + row[-1]).encode())
                digest = h(cfpb.keypat.sub(" ", text.lower()).strip().encode())
                # Same as the initial archive processing, now restricted to Jan-Oct 2022.
                if digest not in unique or (dt, uid) < unique[digest][:2]:
                    unique[digest] = (dt, uid, cell, text)
    candidates = []
    seen = set()
    for dt, uid, cell, text in unique.values():
        if cell is None:
            continue
        require(uid[:18] not in seen, "2022 ID collision")
        seen.add(uid[:18])
        stats[cell]["unique"] += 1
        if len(text) > 470 or re.search(r"\d|@|www\.|https?://", text):
            continue
        if len(grams(text)) < 40:
            continue
        stats[cell]["eligible"] += 1
        candidates.append((h(("gained26/later/" + uid).encode()), uid[:18], dt, cell, text))
    return sorted(candidates)


def validation(later, truth, old):
    require(
        len(later) == len(truth) and later.keys() == truth.keys() and not old.keys() & later.keys(),
        "later key overlap",
    )
    labels = Counter()
    a, b = prior_index(old), Index()
    nearest_old = nearest_new = 0.0
    for uid, row in sorted(later.items()):
        require(
            set(row) == {"task", "text"}
            and row["task"] in tasks
            and re.fullmatch("[0-9a-f]{18}", uid),
            "later input schema",
        )
        gold = truth[uid]
        require(
            type(gold["y"]) is int
            and gold["y"] in range(4)
            and gold == dict(task=row["task"], y=gold["y"], group=uid, split="later"),
            "later target schema",
        )
        text = row["text"]
        require(
            len(text) <= 470 and not re.search(r"\d|@|www\.|https?://", text),
            "old text filter violation",
        )
        features = grams(text)
        require(len(features) >= 40, "too few shingles")
        nearest_old = max(nearest_old, a.largest(features))
        nearest_new = max(nearest_new, b.largest(features))
        b.add(features)
        labels[row["task"], gold["y"]] += 1
    require(nearest_old < 0.65 and nearest_new < 0.65, "later shingle overlap violation")
    n = len(later) // 8
    require(
        80 <= n <= 100 and labels == Counter({k: n for k in CELLS}),
        "unbalanced or inadequate later panel",
    )
    return dict(
        n=len(later),
        per_class=n,
        max_previous=nearest_old,
        max_internal=nearest_new,
        previous_pairs=len(later) * len(old),
        internal_pairs=len(later) * (len(later) - 1) // 2,
    )


def assemble(blob):
    old = historical()
    stats = {cell: Counter() for cell in CELLS}
    candidates = filter_source(blob, stats)
    print("eligible by cell", [stats[key]["eligible"] for key in CELLS], flush=True)
    previous = prior_index(old)
    internal = Index()
    accepted = defaultdict(list)
    for _, uid, dt, cell, text in candidates:
        require(uid not in old, "prior ID collision")
        features = grams(text)
        if previous.near(features):
            stats[cell]["prior_near"] += 1
            continue
        if internal.near(features):
            stats[cell]["internal_near"] += 1
            continue
        internal.add(features)
        accepted[cell].append((uid, dt, text))
        stats[cell]["available"] += 1
    n = min(100, min(len(accepted[k]) for k in CELLS))
    print("available by cell", [len(accepted[key]) for key in CELLS], flush=True)
    require(n >= 80, "fewer than 80 eligible cases for at least one issue")
    later, truth = {}, {}
    dates = []
    months = Counter()
    for d, y in CELLS:
        for uid, dt, text in accepted[d, y][:n]:
            require(FIRST <= date.fromisoformat(dt).isoformat() <= LAST, "date outside panel")
            dates.append(dt)
            months[d + "-" + dt[:7]] += 1
            later[uid] = dict(task=d, text=text)
            truth[uid] = dict(task=d, y=y, split="later", group=uid)
    check = validation(later, truth, old)
    sha = {"later": h(serial(later)), "later_truth": h(serial(truth))}
    meta = dict(
        source=dict(url=SOURCE, sha256=EXPECTED, bytes=SIZE),
        historical_sha={k: h((D / (k + ".json")).read_bytes()) for k in ["train", "test"]},
        catalog_sha=h((R / "catalog.json").read_bytes()),
        sha=sha,
        origin_window=[FIRST, LAST],
        selected_window=[min(dates), max(dates)],
        months=months,
        counts={
            f"{d}-{y}": {"prior_near": 0, "internal_near": 0, **stats[d, y], "selected": n}
            for d, y in CELLS
        },
        audit=check,
        normalization="five-character sets as in split.py, Jaccard < 13/20",
        ordering="ascending SHA256(gained26/later/ + full hashed ID), global greedy, first n per cell",
        filters="prior/cfpb.py clean, 2022 exact dedup, split.py cutoff and 40 shingles",
    )
    return dict(later=later, later_truth=truth, meta=meta)


def build(blob):
    docs = assemble(blob)
    for name, path in FILES.items():
        if path.exists():
            require(path.read_bytes() == serial(docs[name]), "existing later file differs")
    for name, path in FILES.items():
        if not path.exists():
            path.write_bytes(serial(docs[name]))
    print("created", docs["meta"]["audit"], docs["meta"]["sha"])
