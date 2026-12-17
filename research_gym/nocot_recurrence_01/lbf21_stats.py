"""Paired, domain-balanced statistics for the LBF-21 experiment.

Each record is one paired variant of a task root.  A root can have several
variants, whose scores are averaged before inference.  Domains receive equal
weight and roots receive equal weight within their domain.

The Hoeffding bounds target the corresponding weighted mean of independent
root effects in [-1, 1].  Independence of roots and a frozen sampling design
are substantive assumptions which a receipt validator must establish.  The
same root must have one global cluster_id, including across repeated seeds.
These functions do not grant scientific status to synthetic fixtures.

The percentile bootstrap is descriptive.  Its interval can collapse when the
observed effects agree, so it is unsuitable as an equivalence or success gate.
Use the two-sided Hoeffding interval for an equivalence claim.  The one-sided
lower and upper bounds each have their stated coverage separately; a joint
claim about both bounds uses the two-sided interval.

Only the Python standard library is required.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import Any


MIN_CONFIRMATORY_ROOTS = 20


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number strictly between 0 and 1")
    result = float(value)
    if not math.isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError(f"{name} must be a finite number strictly between 0 and 1")
    return result


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return value


def _score(value: Any, name: str) -> float:
    if not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite score in [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a finite score in [0, 1]")
    return result


def _effect(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number in [-1, 1]")
    result = float(value)
    if not math.isfinite(result) or not -1.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a finite number in [-1, 1]")
    return result


def _quantile(sorted_values: list[float], probability: float) -> float:
    """Linearly interpolate empirical order statistics, including both ends."""
    index = (len(sorted_values) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    return sorted_values[lower] + (index - lower) * (
        sorted_values[upper] - sorted_values[lower]
    )


def _clip_effect(value: float) -> float:
    return max(-1.0, min(1.0, value))


def paired_summary(
    records: Iterable[Mapping[str, Any]],
    alpha: float = 0.05,
    comparisons: int = 1,
    bootstrap_reps: int = 2000,
    seed: int = 151,
) -> dict[str, Any]:
    """Summarize matched scores with equal domain and within-domain root weight.

    Required record keys are cluster_id, domain, baseline and treatment.
    Scores lie in [0, 1].  All rows from one cluster are averaged with equal
    weight, including repeated decode seeds.  The caller is responsible for
    excluding accidental duplicate receipts using its item/variant identity.

    The one-sided radius is sqrt(2 * sum(w_root**2) * log(m / alpha)).
    The two-sided radius replaces log(m / alpha) with log(2*m / alpha).
    Here m is the preregistered number of confirmatory comparisons.  The
    union bound permits dependence between comparisons.  The bootstrap
    resamples roots within each domain and retains the domain weights.
    """
    alpha = _probability(alpha, "alpha")
    comparisons = _integer(comparisons, "comparisons", 1)
    bootstrap_reps = _integer(bootstrap_reps, "bootstrap_reps", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of paired record mappings")

    by_cluster: dict[str, dict[str, Any]] = {}
    record_count = 0
    try:
        record_iterator = iter(records)
    except TypeError as exc:
        raise ValueError("records must be an iterable of paired record mappings") from exc

    for record_index, record in enumerate(record_iterator):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {record_index} must be a mapping")
        missing = {"cluster_id", "domain", "baseline", "treatment"} - record.keys()
        if missing:
            raise ValueError(f"record {record_index} is missing {sorted(missing)}")
        cluster_id, domain = record["cluster_id"], record["domain"]
        if not isinstance(cluster_id, str) or not cluster_id.strip():
            raise ValueError(f"record {record_index} has an empty or invalid cluster_id")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"record {record_index} has an empty or invalid domain")
        baseline = _score(record["baseline"], f"record {record_index} baseline")
        treatment = _score(record["treatment"], f"record {record_index} treatment")
        if cluster_id in by_cluster and by_cluster[cluster_id]["domain"] != domain:
            raise ValueError(f"cluster {cluster_id!r} spans more than one domain")
        cluster = by_cluster.setdefault(
            cluster_id, {"domain": domain, "baseline": [], "treatment": []}
        )
        cluster["baseline"].append(baseline)
        cluster["treatment"].append(treatment)
        record_count += 1

    if not by_cluster:
        raise ValueError("records must contain at least one paired task root")

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cluster_id in sorted(by_cluster):
        cluster = by_cluster[cluster_id]
        count = len(cluster["baseline"])
        baseline = math.fsum(cluster["baseline"]) / count
        treatment = math.fsum(cluster["treatment"]) / count
        by_domain[cluster["domain"]].append(
            {
                "cluster_id": cluster_id,
                "baseline": baseline,
                "treatment": treatment,
                "delta": treatment - baseline,
                "variant_count": count,
            }
        )

    domain_count = len(by_domain)
    domains: dict[str, dict[str, Any]] = {}
    weighted_square_terms: list[float] = []
    bootstrap_domains: list[list[float]] = []
    for domain in sorted(by_domain):
        roots = by_domain[domain]
        count = len(roots)
        root_weight = 1.0 / (domain_count * count)
        weighted_square_terms.extend([root_weight * root_weight] * count)
        effects = [root["delta"] for root in roots]
        bootstrap_domains.append(effects)
        domains[domain] = {
            "cluster_count": count,
            "record_count": sum(root["variant_count"] for root in roots),
            "baseline": math.fsum(root["baseline"] for root in roots) / count,
            "treatment": math.fsum(root["treatment"] for root in roots) / count,
            "delta": math.fsum(effects) / count,
            "root_weight": root_weight,
        }

    macro_baseline = math.fsum(d["baseline"] for d in domains.values()) / domain_count
    macro_treatment = math.fsum(d["treatment"] for d in domains.values()) / domain_count
    macro_delta = math.fsum(d["delta"] for d in domains.values()) / domain_count
    sum_squared_weights = math.fsum(weighted_square_terms)
    one_sided_radius = math.sqrt(
        2.0 * sum_squared_weights * math.log(comparisons / alpha)
    )
    two_sided_radius = math.sqrt(
        2.0 * sum_squared_weights * math.log(2.0 * comparisons / alpha)
    )

    interval = None
    if bootstrap_reps:
        rng = random.Random(seed)
        bootstrap_values: list[float] = []
        for _ in range(bootstrap_reps):
            domain_means = []
            for effects in bootstrap_domains:
                count = len(effects)
                domain_means.append(
                    math.fsum(effects[rng.randrange(count)] for _ in range(count)) / count
                )
            bootstrap_values.append(math.fsum(domain_means) / domain_count)
        bootstrap_values.sort()
        tail = alpha / (2.0 * comparisons)
        interval = [
            _quantile(bootstrap_values, tail),
            _quantile(bootstrap_values, 1.0 - tail),
        ]

    return {
        "macro_baseline": macro_baseline,
        "macro_treatment": macro_treatment,
        "macro_delta": macro_delta,
        "record_count": record_count,
        "cluster_count": len(by_cluster),
        "domain_count": domain_count,
        "domains": domains,
        "sum_squared_root_weights": sum_squared_weights,
        "effective_root_count": 1.0 / sum_squared_weights,
        "minimum_confirmatory_roots": MIN_CONFIRMATORY_ROOTS,
        "meets_root_count_minimum": len(by_cluster) >= MIN_CONFIRMATORY_ROOTS,
        "hoeffding": {
            "method": "weighted independent-root bounded differences",
            "alpha": alpha,
            "comparisons": comparisons,
            "one_sided_radius": one_sided_radius,
            "one_sided_lower": _clip_effect(macro_delta - one_sided_radius),
            "one_sided_upper": _clip_effect(macro_delta + one_sided_radius),
            "two_sided_radius": two_sided_radius,
            "two_sided_interval": [
                _clip_effect(macro_delta - two_sided_radius),
                _clip_effect(macro_delta + two_sided_radius),
            ],
            "assumption": "independent roots, frozen scores and sampling design",
        },
        "bootstrap": {
            "label": "descriptive stratified cluster percentile interval",
            "interval": interval,
            "reps": bootstrap_reps,
            "seed": seed,
            "tail_probability": alpha / (2.0 * comparisons),
            "singleton_domains": [
                domain for domain, summary in domains.items() if summary["cluster_count"] == 1
            ],
            "usable_as_equivalence_gate": False,
        },
    }


def required_clusters_for_hoeffding(
    effect: float,
    floor: float,
    alpha: float = 0.05,
    comparisons: int = 1,
) -> int:
    """Return the smallest balanced root count whose expected bound clears floor.

    This is a precision calculation at a supplied observed mean effect.  It
    does not guarantee power at an unknown population effect.  Equal root
    weights give sum(w**2)=1/n; unequal domain sizes need at least this many
    roots and may need more.  A run with several equally weighted domains
    should round the count up to a multiple of its domain count.

    The lower bound must be strictly greater than floor.  The repository's
    minimum of 20 independent roots applies in addition to that inequality.
    """
    effect = _effect(effect, "effect")
    floor = _effect(floor, "floor")
    alpha = _probability(alpha, "alpha")
    comparisons = _integer(comparisons, "comparisons", 1)
    if effect <= floor:
        raise ValueError("effect must be strictly greater than floor")
    raw_count = 2.0 * math.log(comparisons / alpha) / ((effect - floor) ** 2)
    count = max(MIN_CONFIRMATORY_ROOTS, math.floor(raw_count) + 1)
    # Keep the strict inequality true at floating-point boundary cases.
    while effect - math.sqrt(2.0 * math.log(comparisons / alpha) / count) <= floor:
        count += 1
    return count


def required_sham_roots(quantile: float = 0.95, coverage: float = 0.95) -> int:
    """Return n so an iid sham maximum bounds the chosen quantile with coverage.

    Under iid continuous sham draws, P(maximum >= population quantile q)
    equals 1-q**n.  Discrete distributions give conservative coverage using
    the usual lower quantile.  Both defaults produce 59 independent roots.
    This count concerns independent sham roots, including their full scoring
    procedure; repeated variants of one root provide one independent unit.
    """
    quantile = _probability(quantile, "quantile")
    coverage = _probability(coverage, "coverage")
    count = math.ceil(math.log1p(-coverage) / math.log(quantile))
    while 1.0 - quantile**count < coverage:
        count += 1
    return count
