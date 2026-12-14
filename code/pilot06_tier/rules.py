"""Timing only. The initial debit includes the old Pod's stopped storage."""

import re
from dataclasses import replace
from pilot06_ops.budget import Meter, PILOT, number
from pilot06_fresh.criteria import check
from . import LIMIT, FREEZE, PRIOR, MODELS, OPEN, END, BIND


def ranked(products, now):
    """Only use a positive Secure offer with named availability, never global stock alone."""
    choices = []
    if now >= END:
        return choices
    for model, (name, gb) in MODELS.items():
        matches = [p for p in products if p.get("gpuId") == name]
        if len(matches) != 1:
            continue
        p = matches[0]
        price = p.get("securePricePerHr")
        if not (
            p.get("available") is True
            and p.get("secureCloud") is True
            and p.get("memoryInGb") == gb
            and type(price) in (int, float)
            and 0 < price <= 0.60
        ):
            continue
        primary = model == "RTX A5000" and price <= 0.27
        if not primary and now < OPEN:
            continue
        centers = sorted(
            {
                x["dataCenterId"]
                for x in p.get("dataCenterAvailability") or []
                if re.fullmatch("[A-Z0-9-]+", x.get("dataCenterId") or "")
                and x.get("secureCloud", True) is True
                and x.get("cloudType", "SECURE") == "SECURE"
                and str(x.get("stockStatus")).lower() in ("high", "medium", "low")
            }
        )
        if centers:
            choices.append(
                dict(
                    primary=primary,
                    model=model,
                    price=price,
                    gpu=name,
                    memory=gb,
                    centers=centers,
                    available=True,
                    secure=True,
                    eligible=True,
                )
            )
    return sorted(choices, key=lambda x: (not x["primary"], x["price"], x["gpu"]))


def validate(cfg, now):
    m = Meter(**cfg["meter"])
    check(
        cfg.get("pilot") == PILOT
        and cfg.get("revision") == "e535c"
        and cfg["gpu"] in MODELS
        and cfg.get("dedicated_disposable_pod") == cfg["pod_id"]
        and cfg.get("prepaid_only") is True
        and cfg.get("automatic_refill") is False
        and cfg.get("no_other_resources") is True
        and cfg.get("network_volume") is False
        and cfg.get("quote_verified") is True
        and cfg.get("secure_cloud") is True,
        "dedicated Secure instance required",
    )
    check(
        m.gpu_usd_h <= 0.60
        and (cfg["gpu"] != "RTX A5000" or m.gpu_usd_h > 0.27)
        and m.total_disk_gb == 240
        and m.disk_usd_gb_month >= 0.10
        and m.prior_usd >= PRIOR - 1e-9
        and LIMIT <= number(cfg["balance_at_start_usd"]) + m.prior_usd <= 20
        and OPEN <= m.started < END
        and m.started <= now < m.started + 3600
        and m.cost(m.started, 3600 + 9000) < LIMIT,
        "wrong path, time, rate or spend",
    )
    return m


def choose(meter, now, est, transfer):
    """Base copy and binding are additional. remaining() already includes the final transfer."""
    check(now >= meter.started + 3600 and est.middle_count == 8, "premature selection")
    lookup = []
    decision = dict(
        pilot=PILOT,
        pairs=None,
        schedule=None,
        selection_usd=FREEZE,
        hourly_with_disk_usd=meter.rate,
        already_counted_usd=meter.cost(now),
        projected_usd={},
        close_s_by_pairs={},
        additional_s=est.export + BIND,
    )
    for n, schedule, key, count in (
        (3, "full", "3", 8),
        (2, "full", "2", 8),
        (2, "sparse", "sparse_2", 1),
    ):
        close = max(9000, number(transfer) * (15 + 36 * n) / 3 * 1.1)
        option = replace(est.update(close=close), middle_count=count)
        total = meter.cost(now, option.remaining(n) + est.export + BIND)
        decision["projected_usd"][key] = total
        decision["close_s_by_pairs"][str(n)] = option.close
        lookup.append((n, schedule, total, option))
    for n, schedule, total, option in lookup:
        if total <= FREEZE:
            decision.update(pairs=n, schedule=schedule)
            return decision, option
    return decision, None


def adjusted(est, first, elapsed, smoke_mean):
    check(len(first) == 8, "eight S1 times required")
    mean = sum(map(number, first)) / 8
    scale = mean / smoke_mean if mean > 1.25 * number(smoke_mean) else 1.0
    return (
        est.update(s1=elapsed, i1_k1=scale * est.i1_k1, i1_k4=scale * est.i1_k4),
        mean,
        scale,
    )
