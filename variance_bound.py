"""Bound cumulative PCA variance on the original normalized histograms."""

import json
from fractions import Fraction

from review import check, load


def bounds(record):
    check(record)
    rows, bins = record["histograms"]
    k = record["features"][1]
    # Each row sums to one. Centering also makes the column sums zero.
    rank_limit = min(rows - 1, bins - 1)
    if not 1 <= k < rank_limit:
        raise ValueError("Expected room for additional components")
    value = record["retained_percent"]
    if type(value) not in (int, float):
        raise ValueError("Expected a numeric percentage")
    reported = Fraction(str(value))
    if (reported * 100).denominator != 1:
        raise ValueError("Expected a percentage rounded to hundredths")
    half_step = Fraction(1, 200)
    low = max(reported - half_step, Fraction(100 * k, rank_limit))
    high = min(reported + half_step, Fraction(100))
    if low > high:
        raise ValueError("Variance contradicts the ordered component shares")

    # The leading j of the remaining shares have at least their average.
    # No additional share can exceed the average of the first k.
    return {
        m: (
            low + (m - k) * (100 - low) / (rank_limit - k),
            min(Fraction(100), high * m / k),
        )
        for m in range(k, rank_limit + 1)
    }


def audit(record):
    intervals = bounds(record)
    result = []
    for m, (lower, upper) in intervals.items():
        # Round outwards, so the displayed range still contains the true value.
        result.append(
            {
                "components": m,
                "lower_percent": (lower * 1000 // 1) / 1000,
                "upper_percent": -(-upper * 1000 // 1) / 1000,
            }
        )
    return {
        "reported_percent": record["retained_percent"],
        "first_guaranteed_95": next(m for m, (lo, _) in intervals.items() if lo >= 95),
        "intervals": result,
    }


if __name__ == "__main__":
    print(json.dumps(audit(load()), indent=2))
