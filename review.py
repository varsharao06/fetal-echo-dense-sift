"""Check consistency of aggregate notebook output without accessing scans."""

import json
from pathlib import Path


def load():
    return json.loads(Path(__file__).with_name("recorded.json").read_text())


def check(d):
    n, side, step, words = (
        d[key] for key in ("images", "image_side", "grid_step", "visual_words")
    )
    if any(type(x) is not int or x <= 0 for x in (n, side, step, words)):
        raise ValueError("Expected positive dimensions")
    per_image = len(range(0, side, step)) ** 2
    if n * per_image != d["total_descriptors"]:
        raise ValueError("Inconsistent descriptor total")
    if d["histograms"] != [n, words]:
        raise ValueError("Histogram shape disagrees with vocabulary")
    rows, k = d["features"]
    if rows != n or type(k) is not int or not 1 <= k <= min(n, words):
        raise ValueError("Unexpected feature shape")
    if not 0 <= d["retained_percent"] <= 100:
        raise ValueError("Invalid variance percentage")
    return per_image


if __name__ == "__main__":
    record = load()
    each = check(record)
    print(
        f"{record['images']} images × {each:,} grid points = {record['total_descriptors']:,} descriptors"
    )
    print(
        f"Histogram shape {record['histograms']} → feature shape {record['features']}"
    )
    print(f"Recorded PCA variance retained {record['retained_percent']:.2f}%")
    if not record["split_completed"]:
        print("No labeled split or classification score in this run.")
