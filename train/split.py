"""Local-only extraction. Public archival source. Never ship the unreduced raw archive."""

import collections
import hashlib
import json
import re

from storage import DATA as D

R = D
tasks = {
    "a": (
        "Checking or savings account",
        [
            "Closing an account",
            "Managing an account",
            "Opening an account",
            "Problem with a lender or other company charging your account",
        ],
    ),
    "b": (
        "Credit card or prepaid card",
        [
            "Fees or interest",
            "Getting a credit card",
            "Problem when making payments",
            "Problem with a purchase shown on your statement",
        ],
    ),
}


def h(b):
    return hashlib.sha256(b).hexdigest()


def write(p, v):
    p.write_bytes((json.dumps(v, sort_keys=True, ensure_ascii=True, indent=1) + "\n").encode())


def read(p):
    return json.loads(p.read_bytes())


def grams(x):
    t = " ".join(re.findall("[a-z]+", re.sub(r"[xX]{2,}", " mask ", x).lower()))
    return set(t[i : i + 5] for i in range(len(t) - 4))


def create():
    src = D / "cfpb/short.jsonl"
    assert h(src.read_bytes()) == read(D / "cfpb/stats.json")["file_sha256"]
    cells = collections.defaultdict(list)
    with src.open(encoding="utf8") as stream:
        for line in stream:
            v = json.loads(line)
            for task, (product, issues) in tasks.items():
                if v["product"] != product or v["issue"] not in issues:
                    continue
                t = v["narrative"]
                if len(t) > 470 or re.search(r"\d|@|www\.|https?://", t):
                    continue
                year = int(v["date"][:4])
                split = "train" if year < 2020 else ("dev" if year == 2020 else "test")
                cells[task, split, issues.index(v["issue"])].append(v)
    seen = {}
    idx = collections.defaultdict(list)
    training = {}
    test = {}
    truth = {}
    stats = {}
    dates = {}

    def offer(v, d, y, s):
        key = v["id"][:18]
        assert key not in seen
        chars = grams(v["narrative"])
        if len(chars) < 40:
            return False
        overlap = collections.Counter(i for g in chars for i in idx[g])
        if any(1.65 * ov >= 0.65 * (len(chars) + seen[i]) for i, ov in overlap.items()):
            return False
        seen[key] = len(chars)
        for g in chars:
            idx[g].append(key)
        if s == "train":
            training[key] = dict(task=d, text=v["narrative"], y=y)
        else:
            test[key] = dict(task=d, text=v["narrative"])
            truth[key] = dict(task=d, y=y, split=s, group=key)
        dates[key] = v["date"]
        return True

    for s, n in [("train", 96), ("dev", 24), ("test", 100), ("reserve", 320)]:
        for task in tasks:
            for y in range(4) if s != "reserve" else [None]:
                pool = (
                    cells[task, s, y]
                    if y is not None
                    else sum([cells[task, "test", c] for c in range(4)], [])
                )
                count = 0
                skip = 0
                for v in sorted(pool, key=lambda v: h(("gained26/" + s + "/" + v["id"]).encode())):
                    if v["id"][:18] in seen:
                        continue
                    j = tasks[task][1].index(v["issue"])
                    if not offer(v, task, j, s):
                        skip += 1
                        continue
                    count += 1
                    if count == n:
                        break
                assert count == n, (task, s, y, count)
                stats[f"{task}-{s}-{y}"] = dict(n=n, skipped=skip)
    items = {"train": training, "test": test, "truth": truth, "dates": dates}
    for name, value in items.items():
        write(D / (name + ".json"), value)
    write(R / "catalog.json", tasks)
    ct = collections.Counter((v["task"], v["y"]) for v in truth.values() if v["split"] == "reserve")
    meta = dict(
        counts=stats,
        reserve={d: [ct[d, j] for j in range(4)] for d in tasks},
        sha={p: h((D / (p + ".json")).read_bytes()) for p in items},
        source={p: read(D / f"cfpb/{p}.json")["sha256"] for p in ["part2", "part3"]},
        pool=h(src.read_bytes()),
    )
    write(R / "split.json", meta)
    print(len(training), len(test), meta["reserve"], sum(k["skipped"] for k in stats.values()))
