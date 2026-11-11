"""Regenerate the figures used by the final report from recorded experiment cases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXPERIMENT = ROOT / "outputs" / "full-experiment"
FIGURES = HERE / "figures"
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))
sys.path[:0] = [str(EXPERIMENT / "source"), str(ROOT)]

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from explainable_pipeline import explain_canny, hough_circle_trace
from coin_detection import read_image


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compute_trace(image, config):
    g, c, h = (config[key] for key in ("gaussian", "canny", "hough"))
    trace = explain_canny(image, sigma=g["sigma"], kernel_size=g["kernel_size"],
                          low=c["threshold1"], high=c["threshold2"])
    circles, votes, profile = hough_circle_trace(
        trace, min_radius=h["minRadius"], max_radius=h["maxRadius"],
        min_dist=h["minDist"], max_circles=30, min_relative_vote=.25)
    smooth = cv2.GaussianBlur(votes, (5, 5), 1.)
    return trace, circles, smooth, profile


def replay(tag, config):
    recorded = read_json(EXPERIMENT / "cases" / tag / "diagnostics.json")
    image = read_image(ROOT / recorded["entry"]["image"])
    assert recorded["scale"] == 1, "Selected figures should use original pixels."
    trace, circles, smooth, profile = compute_trace(image, config)
    assert circles == recorded["custom"], tag
    for name in ("edges", "nms", "strong", "weak"):
        key = "edge_pixels" if name == "edges" else name
        assert np.count_nonzero(getattr(trace, name)) == recorded[key], (tag, name)
    assert np.isclose(max(3., .25 * smooth.max()), recorded["smoothed_center_threshold"])
    assert np.array_equal(profile, recorded["strongest_center_radius_votes"]["votes"])
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), trace, smooth, recorded


def save(name, array):
    display = {"cmap": "gray", "vmin": 0, "vmax": 255} if array.ndim == 2 else {}
    plt.imsave(FIGURES / (name + ".png"), array, **display)


def gray(array, hi=255):
    return np.uint8(np.clip(array.astype(np.float32) / hi, 0, 1) * 255)


def color(array, vmin, vmax, cmap):
    return colormaps[cmap](Normalize(vmin, vmax, clip=True)(array), bytes=True)[..., :3].copy()


def overlay(base, entries, ink=(0, 235, 255), thickness=1):
    out = base.copy()
    for circle in entries:
        center = tuple(round(circle[k]) for k in ("x", "y"))
        radius = circle["r"]
        axes = tuple(round(circle.get(k, radius)) for k in ("a", "b"))
        cv2.ellipse(out, center, axes, 0, 0, 360, ink, thickness, cv2.LINE_AA)
        cv2.circle(out, center, 2, ink, -1, cv2.LINE_AA)
    return out


def marks(img, points):
    for x, y in points:
        cv2.drawMarker(img, (x, y), (59, 238, 255), cv2.MARKER_CROSS, 11, 1, cv2.LINE_AA)
    return img


def profile_plot(data, *, name, ymax, label):
    r, v = (data[k] for k in ("radii", "votes"))
    peak = int(np.argmax(v))
    fig = Figure(figsize=(2.12, 1.55), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot(r, v, "-o", color="#146b80", linewidth=1.9, markersize=3)
    ax.scatter(r[peak], v[peak], color="#ae421e", s=38, zorder=3)
    ax.annotate(f"{r[peak]} px / {int(v[peak])}", (r[peak], v[peak]),
                xytext=label, color="#8e361a", fontsize=7.8)
    ax.set(xlabel="Radius (px)", ylabel="Votes", xlim=(11.5, 37.5), ylim=(-6, ymax),
           xticks=[12, 17, 22, 27, 32, 37], yticks=np.arange(0, ymax, 50))
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.tick_params(labelsize=7.5, pad=1, length=2)
    ax.grid(axis="y", color="#dce4e8")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / (name + ".pdf"))


def colorbar(name, vmax, ticks):
    fig = Figure(figsize=(1.55, .34))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([.07, .53, .86, .31])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0, vmax), cmap="inferno"),
                      cax=ax, orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=1.5, pad=1)
    fig.savefig(FIGURES / (name + ".pdf"))


def save_submission_real(config):
    image_path = "data/real/brazilian-coins/85_1477854258.jpg"
    row = next(r for r in read_json(EXPERIMENT / "per_image.json")
               if r["image"] == image_path and r["method"] == "custom")
    image = read_image(ROOT / image_path)
    assert row["scale"] == 1 and image.shape[:2] == (row["input_height"], row["input_width"])
    t, circles, heat, profile = compute_trace(image, config)
    assert [dict(c, id=i) for i, c in enumerate(circles, 1)] == row["circles_detect_px"]
    assert int(np.count_nonzero(t.edges)) == row["edge_pixels"]

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Both crops are for display only. Detection and annotations use the full photograph.
    view = np.s_[32:403, 90:515]
    coin = np.s_[40:131, 158:249]
    save("real-input", rgb[view])
    save("real-gray", gray(t.gray[view]))
    save("real-smooth", gray(t.smooth[view]))
    save("real-diff", gray(np.abs(t.gray[view].astype(float) - t.smooth[view]), 45))
    save("real-magnitude", gray(t.magnitude[coin], 440))
    save("real-nms", gray(t.nms[coin], 440))
    categories = np.zeros_like(rgb)
    categories[t.weak] = (247, 174, 57)
    categories[t.strong] = (255, 255, 255)
    save("real-thresholds", categories[coin])
    save("real-retained", gray(t.edges[coin]))
    save("real-edges", gray(t.edges[view]))
    save("real-heat", marks(color(heat, 0, 80, "inferno"),
                            [(c["x"], c["y"]) for c in circles])[view])
    save("real-final", overlay(rgb, circles, thickness=2)[view])
    h = config["hough"]
    profile_plot(dict(radii=range(h["minRadius"], h["maxRadius"] + 1), votes=profile),
                 name="real-profile", ymax=240, label=(18, 212))
    colorbar("real-votes-80", 80, [0, 20, 40, 60, 80])
    print(f"Real sample replay matches {row['tp']}/{row['fp']}/{row['fn']} TP/FP/FN. "
          f"{int(t.strong.sum())} strong, {int(t.weak.sum())} weak, "
          f"{np.count_nonzero(t.weak & (t.edges > 0))} retained weak.")


def save_dataset_examples():
    entries = read_json(EXPERIMENT / "test_manifest.json")
    indexed = {Path(entry["image"]).name: entry for entry in entries}

    def photo(name):
        return cv2.cvtColor(read_image(ROOT / indexed[name]["image"]), cv2.COLOR_BGR2RGB)

    def fit(image, width, height):
        scale = min(width / image.shape[1], height / image.shape[0])
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def tile(*images):
        canvas = np.full((240, 340, 3), (233, 239, 241), dtype=np.uint8)
        cell_height = len(canvas) // len(images)
        for i, image in enumerate(images):
            image = fit(image, 340, cell_height)
            y = i * cell_height + (cell_height - image.shape[0]) // 2
            x = (340 - image.shape[1]) // 2
            canvas[y:y+image.shape[0], x:x+image.shape[1]] = image
        return canvas

    save("dataset-brazilian", tile(photo("85_1477854258.jpg")[32:403, 90:515]))
    save("dataset-vision", tile(photo("gp2__3.jpeg")))
    save("dataset-unlabeled", tile(photo("ukrainian-coin-pile.jpg")))
    save("dataset-synthetic", tile(photo("noise_1_0.png"), photo("noise_1_3.png")))

    # Crop the original photographs for display at the report's thumbnail size.
    single_coin = photo("IMG_18.jpg")[1631:2431, 1351:1691]
    multiple_coins = photo("IMG_26.jpg")[1020:3180, 606:2694]
    gutter = np.full((240, 6, 3), (233, 239, 241), dtype=np.uint8)
    save("dataset-recognition", np.hstack((
        fit(single_coin, 102, 240), gutter, fit(multiple_coins, 232, 240),
    )))


def save_failure_examples(config):
    _, t, _, _ = replay("low_contrast-failure", config)
    save("weak-nms", gray(t.nms, 120))
    save("weak-edges", gray(t.edges))

    rgb, _, heat, d = replay("crowded-failure", config)
    peaks = []
    for c in d["truth"][:2]:
        x, y = round(c["x"]), round(c["y"])
        patch = heat[y-5:y+6, x-5:x+6]
        i, j = np.unravel_index(patch.argmax(), patch.shape)
        peaks.append((int(x-5+j), int(y-5+i)))
    save("crowded-heat", marks(color(heat, 0, 40, "inferno"), peaks))
    save("crowded-final", overlay(rgb, d["custom"]))

    _, t, heat, _ = replay("tilt-failure", config)
    save("tilt-edges", gray(t.edges))
    save("tilt-heat", color(heat, 0, 6, "inferno"))

    rgb, t, _, d = replay("noise-failure", config)
    save("noise90-edges", gray(t.edges))
    save("noise90-final", overlay(rgb, d["custom"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--submission-real", action="store_true",
                       help="Refresh only the real photograph figures.")
    group.add_argument("--datasets", action="store_true",
                       help="Refresh only the five dataset examples.")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    env = read_json(EXPERIMENT / "environment.json")
    source = (EXPERIMENT / "source" / "explainable_pipeline.py").read_bytes()
    blob = hashlib.sha1(f"blob {len(source)}\0".encode() + source).hexdigest()
    assert blob == env["branch_blobs"]["explainable_pipeline.py"]
    config = env["config"]
    FIGURES.mkdir(exist_ok=True)
    if args.datasets:
        save_dataset_examples()
        return
    if args.submission_real:
        save_submission_real(config)
        return
    save_submission_real(config)
    save_dataset_examples()
    save_failure_examples(config)
    print(f"Verified and wrote {len(list(FIGURES.iterdir()))} figure assets.")


if __name__ == "__main__":
    main()
