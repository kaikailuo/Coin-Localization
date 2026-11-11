"""Replay the report test set with separate edge and circle comparisons."""
import argparse
from collections import defaultdict
import csv
from functools import partial
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark_datasets import MAX_SIDE, scale_circle
from coin_detection import load_config, read_image
from demo_data import evaluate_synthetic
from explainable_pipeline import canny_from_smoothed, hough_circle_trace


METHODS = ("custom", "opencv")
REPEATS = 5
EDGE_TOLERANCE = 2
RELATIVE_VOTE = .25
MAX_CIRCLES = 30
GROUPS = {
    "brazilian-coins": "brazilian",
    "eurocoin-recognition": "recognition",
    "eurocoin-vision": "vision",
    "wikimedia-commons": "unlabeled",
    "skimage-coins": "unlabeled",
    "synthetic-demo": "synthetic",
    "stress": "synthetic",
}


def compare(functions, first, repeats):
    results = {}
    times = {key: [] for key in METHODS}
    for index in range(repeats):
        order = METHODS if (first + index) % 2 == 0 else METHODS[::-1]
        for key in order:
            results.pop(key, None)
            start = perf_counter_ns()
            result = functions[key]()
            times[key].append((perf_counter_ns() - start) / 1e6)
            results[key] = result
            del result
    return results, times


def contour_mask(shape, circles):
    mask = np.zeros(shape, dtype=np.uint8)
    for circle in circles:
        center = round(circle["x"]), round(circle["y"])
        cv2.circle(mask, center, round(circle["r"]), 1, 1)
    return mask


def within_contour_distance(mask):
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    return cv2.distanceTransform(1 - mask, cv2.DIST_L2,
                                 cv2.DIST_MASK_PRECISE) <= EDGE_TOLERANCE


def measure(entry, config, index, repeats=REPEATS):
    image = read_image(ROOT / entry["image"])
    scale = min(1., MAX_SIDE / max(image.shape[:2]))
    if scale < 1.:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gaussian, canny, hough = (config[k] for k in ("gaussian", "canny", "hough"))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = gaussian["kernel_size"]
    smooth = cv2.GaussianBlur(gray, (kernel, kernel), gaussian["sigma"])
    custom_canny = partial(canny_from_smoothed, gray, smooth,
                           low=canny["threshold1"], high=canny["threshold2"])

    def custom_circles():
        circles, _, _ = hough_circle_trace(
            custom_canny(), min_radius=hough["minRadius"], max_radius=hough["maxRadius"],
            min_dist=hough["minDist"], max_circles=MAX_CIRCLES, min_relative_vote=RELATIVE_VOTE)
        return circles

    def opencv_circles():
        raw = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, **hough)
        circles = [] if raw is None else raw[0].tolist()
        circles.sort(key=lambda circle: (circle[1], circle[0]))
        return [{"x": x, "y": y, "r": r} for x, y, r in circles]

    edge_functions = {
        "custom": lambda: custom_canny().edges,
        "opencv": partial(cv2.Canny, smooth, **canny, apertureSize=3, L2gradient=True),
    }
    edges, edge_times = compare(edge_functions, index, repeats)
    circles, circle_times = compare(
        {"custom": custom_circles, "opencv": opencv_circles}, index + 1, repeats)
    truth = None if entry["truth"] is None else [scale_circle(c, scale) for c in entry["truth"]]
    # The noise series keeps all target contours visible while varying just one factor.
    contour = None
    if entry["source"] == "stress" and entry["scene"] == "noise":
        contour = contour_mask(gray.shape, truth)
    rows = []
    for key in METHODS:
        found = [dict(c, id=i) for i, c in enumerate(circles[key], 1)]
        result = evaluate_synthetic(found, truth) if truth is not None else None
        edge = (edges[key] != 0).astype(np.uint8)
        edge_stats = None
        if contour is not None:
            edge_stats = {
                "near_truth": int(np.count_nonzero(edge & within_contour_distance(contour))),
                "near_detection": int(np.count_nonzero(contour & within_contour_distance(edge))),
                "truth_pixels": int(contour.sum()),
            }
        rows.append({
            **{k: v for k, v in entry.items() if k != "truth"},
            "group": GROUPS[entry["source"]], "method": key, "scale": scale,
            "edge_pixels": int(edge.sum()), "edge_scores": edge_stats,
            "edge_ms": median(edge_times[key]), "edge_repeats_ms": edge_times[key],
            "circle_ms": median(circle_times[key]), "circle_repeats_ms": circle_times[key],
            "detected": len(found), "circles_detect_px": found,
            "circles_original_px": [scale_circle(c, 1 / scale) for c in found],
            "circle_scores": result,
        })
    return rows


def circle_summary(rows):
    scores = [row["circle_scores"] for row in rows if row["circle_scores"] is not None]
    result = {"images": len(rows), "circle_ms": median(row["circle_ms"] for row in rows),
              "detected": sum(row["detected"] for row in rows)}
    if scores:
        tp = sum(score["matched_count"] for score in scores)
        fp = sum(len(score["false_positive_ids"]) for score in scores)
        fn = sum(len(score["missed_truth_ids"]) for score in scores)
        matches = [match for score in scores for match in score["matches"]]
        result.update(
            tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / (tp + fn) if tp + fn else None,
            f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            center_px=sum(m["center_error_px"] for m in matches) / tp if tp else None,
            radius_px=sum(m["radius_error_px"] for m in matches) / tp if tp else None,
        )
    return result


def edge_summary(rows):
    scored = [row for row in rows if row["edge_scores"] is not None]
    result = {"images": len(rows), "edge_ms": median(row["edge_ms"] for row in rows)}
    if scored:
        detected = sum(row["edge_pixels"] for row in scored)
        contour = sum(row["edge_scores"]["truth_pixels"] for row in scored)
        result.update(
            edge_pixels=detected, contour_images=len(scored),
            precision=sum(row["edge_scores"]["near_truth"] for row in scored) / detected if detected else None,
            coverage=sum(row["edge_scores"]["near_detection"] for row in scored) / contour,
        )
    return result


def group_rows(rows, *keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped.items()


def write_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "outputs/full-experiment/test_manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/report-revision/benchmark")
    args = parser.parse_args()
    config = load_config(ROOT / "config.toml")
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    cv2.setNumThreads(1)
    measure(entries[0], config, 0, repeats=3)
    rows = []
    for index, entry in enumerate(entries):
        rows.extend(measure(entry, config, index))
        if (index + 1) % 25 == 0:
            print(f"Compared {index + 1}/{len(entries)} images", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest": str(args.manifest), "config": config, "repeats": REPEATS,
        "warmup_repeats": 3, "threads": cv2.getNumThreads(), "resize_long_side": MAX_SIDE,
        "edge_tolerance_px": EDGE_TOLERANCE, "opencv_standalone_l2": True,
        "custom_relative_vote": RELATIVE_VOTE, "custom_max_circles": MAX_CIRCLES,
        "python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
        "os": platform.platform(), "per_image": rows,
    }
    (args.output / "per_image.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_table(args.output / "canny_by_dataset.csv", [
        dict(group=group, method=method, **edge_summary(rs))
        for (group, method), rs in group_rows(rows, "group", "method")
    ])
    write_table(args.output / "canny_by_noise.csv", [
        dict(sigma=sigma, method=method, **edge_summary(rs))
        for (sigma, method), rs in group_rows(
            (row for row in rows if row["edge_scores"] is not None), "level", "method")
    ])
    write_table(args.output / "circles_by_reference.csv", [
        dict(group=group, source=source, reference=reference, method=method, **circle_summary(rs))
        for (group, source, reference, method), rs in group_rows(
            rows, "group", "source", "reference", "method")
    ])
    print(f"Compared {len(entries)} images. Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
