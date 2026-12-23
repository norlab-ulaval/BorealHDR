"""SIFT feature benchmark of the seven AE methods (Fig. 4 of the paper).

Runs the repository's Image_Emulator and Metric classes on the excerpts that
fetch_excerpts.py downloaded, then measures the grid coverage of the keypoints
and the matches between consecutive images. The authors' benchmark script is
not in the repository. The SIFT parameters and the 20 x 20 grid are those of
the first author's visualize_features.py (norlab-ulaval/norlab_scripts); the
rule to accept a match is not published, so several are counted.

Usage: feature_benchmark.py <excerpts> <results>
Environment: JOBS (default 3), WARMUP (default 3), SETTLE (default 15),
CONTRAST (SIFT contrast threshold, default 0.04), GRAY ("bayer", the default,
demosaics as the repository does; "direct" takes the image as it is, because
the downloadable images are monochrome). Use a new results folder for each.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

METHODS = {"fixed": ("fixed", 0), "30%": ("classical", 30),
           "50%": ("classical", 50), "70%": ("classical", 70),
           "Shim": ("shim", 0), "Zhang": ("zhang", 0), "Kim": ("kim", 0)}
# Medians of Fig. 4a and 4b. The text gives 67.3, 66.0 and 674; the others are
# measured on the figure at 600 dpi, which gives 67.4, 66.1 and 676 for those.
PAPER_GRID = {"fixed": 72.6, "30%": 73.1, "50%": 74.3, "70%": 67.3,
              "Shim": 72.6, "Zhang": 72.3, "Kim": 66.0}
PAPER_MATCHES = {"fixed": 674, "30%": 545, "50%": 657, "70%": 492,
                 "Shim": 509, "Zhang": 615, "Kim": 487}
RULES = ("cross", "ratio0.7", "ratio0.75", "ratio0.8", "ransac")
MAIN_RULE = "ratio0.75"
GRID_MARGIN = 10.0
JOBS = int(os.environ.get("JOBS", "3"))
WARMUP = int(os.environ.get("WARMUP", "3"))
SETTLE = int(os.environ.get("SETTLE", "15"))
CONTRAST = float(os.environ.get("CONTRAST", "0.04"))
GRAY = os.environ.get("GRAY", "bayer")
INITIAL = 4.0


def grid_coverage(keypoints, shape, cells=20):
    """Return the % of grid cells that hold at least one keypoint."""
    if not keypoints:
        return 0.0
    points = np.array([k.pt for k in keypoints])
    column = np.minimum(points[:, 0] // (shape[1] / cells), cells - 1)
    row = np.minimum(points[:, 1] // (shape[0] / cells), cells - 1)
    return 100.0 * len(np.unique(row * cells + column)) / cells ** 2


def count_matches(first, second):
    """Count the matches between two images under each acceptance rule."""
    (points1, desc1), (points2, desc2) = first, second
    if len(points1) < 2 or len(points2) < 2:
        return dict.fromkeys(RULES, 0)
    square = (np.sum(desc1 ** 2, 1)[:, None] + np.sum(desc2 ** 2, 1)[None]
              - 2 * desc1 @ desc2.T)
    best = np.argmin(square, 1)
    index = np.arange(len(best))
    back = np.argmin(square, 0)
    nearest = np.sqrt(np.maximum(square[index, best], 0))
    square[index, best] = np.inf
    ratio = nearest / np.maximum(np.sqrt(np.maximum(square.min(1), 0)), 1e-6)
    counts = {"cross": int(np.sum(back[best] == index))}
    for limit in (0.7, 0.75, 0.8):
        counts[f"ratio{limit}"] = int(np.sum(ratio < limit))
    keep = ratio < 0.8
    counts["ransac"] = 0
    if keep.sum() >= 8:
        cv2.setRNGSeed(0)
        mask = cv2.findFundamentalMat(points1[keep], points2[best[keep]],
                                      cv2.FM_RANSAC, 1.0, 0.99)[1]
        counts["ransac"] = 0 if mask is None else int(mask.sum())
    return counts


def run_method(task):
    """Run one AE method on one excerpt and return its measurements."""
    folder, name, output = task
    target = output / f"{folder.name}_{name.replace('%', '')}.json"
    if target.is_file():
        return json.loads(target.read_text())
    from classes.class_auto_exposure_methods import Metric
    from classes.class_image_emulator import Image_Emulator
    cv2.setNumThreads(1)
    np.random.seed(0)
    begin = time.time()
    start = json.loads((folder / "excerpt.json").read_text())["start"]
    camera = folder / "camera_left"
    emulator = Image_Emulator(camera, "radiance", "closer_least_sat", True)
    files = [sorted(p.name for p in (camera / str(b)).iterdir())
             for b in emulator.bracketing_values]
    metric = Metric(*METHODS[name])
    if name == "Zhang":
        # Metric_Zhang assumes 1920 x 1200 images, as in the bundled sample;
        # the downloadable sequences have 960 x 600.
        metric.metric_class.weights = metric.metric_class.calculate_weight(
            emulator.get_bracket_image(0).size)
    exposure = INITIAL

    def step(cycle, value, load=True):
        if load:
            emulator.update_image_list([f[cycle] for f in files])
        return emulator.emulate_image(value)

    if name == "fixed":  # chosen once, at the beginning of the sequence
        for cycle in range(start):
            image = step(cycle, exposure)["emulated_img"]
            exposure = metric.find_next_exposure_time(image, exposure)
    else:  # let the closed loop settle on the first image of the window
        for repeat in range(SETTLE):
            image = step(start, exposure, repeat == 0)["emulated_img"]
            previous = exposure
            exposure = metric.find_next_exposure_time(image, exposure)
            if name != "Kim" and abs(exposure / previous - 1) < 0.002:
                break

    sift = cv2.SIFT_create(6000, 3, CONTRAST, 10, 1.6)
    frames, previous = [], None
    for cycle in range(start, len(files[0])):
        out = step(cycle, exposure)
        if cycle - start >= WARMUP:
            gray = out["emulated_img"]
            if GRAY == "bayer":
                gray = cv2.cvtColor(gray, cv2.COLOR_BAYER_RG2GRAY)
            gray = (gray / 16).astype(np.uint8)
            keys, desc = sift.detectAndCompute(gray, None)
            feature = (np.float32([k.pt for k in keys]), desc)
            frames.append({
                "exposure": float(exposure),
                "bracket": float(out["exposure_time"]),
                "mean": float(gray.mean()), "keypoints": len(keys),
                "grid": grid_coverage(keys, gray.shape),
                "matches": (None if previous is None
                            else count_matches(previous, feature))})
            previous = feature
        exposure = metric.find_next_exposure_time(out["emulated_img"],
                                                  exposure)
    result = {"sequence": folder.name, "method": name, "frames": frames,
              "seconds": time.time() - begin}
    target.write_text(json.dumps(result))
    print(f"{folder.name} {name}: {result['seconds']:.0f} s", flush=True)
    return result


def summarise(results):
    """Print the medians next to the paper's and the result of the checks."""
    grid, matches, success = {}, {}, {}
    print("method  exposure  keypoints  grid % [quartiles] (paper)  "
          + "  ".join(RULES) + "  (paper)")
    for name in METHODS:
        runs = [r["frames"] for r in results if r["method"] == name]
        frames = [f for r in runs for f in r]
        cover = [f["grid"] for f in frames]
        pairs = [f["matches"] for f in frames if f["matches"]]
        grid[name] = float(np.median(cover))
        matches[name] = {rule: float(np.median([p[rule] for p in pairs]))
                         for rule in RULES}
        success[name] = [100 * float(np.mean([
            min(f["matches"][MAIN_RULE] for f in r if f["matches"]) >= limit
            for r in runs])) for limit in (5, 10, 100, 300)]
        low, high = np.percentile(cover, [25, 75])
        print(f"{name:6s} {np.median([f['exposure'] for f in frames]):8.2f} "
              f"{np.median([f['keypoints'] for f in frames]):9.0f}  "
              f"{grid[name]:6.1f} [{low:.1f}, {high:.1f}] "
              f"({PAPER_GRID[name]:.1f})  "
              + "  ".join(f"{matches[name][r]:.0f}" for r in RULES)
              + f"  ({PAPER_MATCHES[name]})")
    print(f"excerpts with at least 5, 10, 100, 300 matches ({MAIN_RULE}) in "
          "every pair, %:")
    for name, values in success.items():
        print(f"{name:6s} " + " ".join(f"{v:5.0f}" for v in values))

    main_rule = {n: m[MAIN_RULE] for n, m in matches.items()}
    checks = {
        f"A grid medians within {GRID_MARGIN:.0f} points of Fig. 4a":
            all(abs(grid[n] - PAPER_GRID[n]) <= GRID_MARGIN for n in grid),
        "B 70% and Kim have the two lowest grid medians":
            set(sorted(grid, key=grid.get)[:2]) == {"70%", "Kim"},
        "C fixed has the highest median number of matches":
            max(main_rule, key=main_rule.get) == "fixed",
        "D 70% and Kim have fewer matches than fixed, 50% and Zhang":
            max(main_rule["70%"], main_rule["Kim"])
            < min(main_rule[n] for n in ("fixed", "50%", "Zhang")),
    }
    for label, passed in checks.items():
        print(f"[bench] {label}: {'PASS' if passed else 'FAIL'}")
    done = all(checks.values())
    print(f"[bench] RESULT: {'PASS' if done else 'FAIL'}")
    return done


def main():
    """Run every method on every complete excerpt."""
    data, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    folders = sorted(p.parent for p in data.glob("*/excerpt.json"))
    print(f"{len(folders)} excerpts, {len(METHODS)} methods, "
          f"contrast threshold {CONTRAST}, gray {GRAY}")
    tasks = [(f, n, output) for f in folders for n in METHODS]
    with Pool(JOBS) as pool:
        results = pool.map(run_method, tasks, chunksize=1)
    return 0 if summarise(results) else 1


if __name__ == "__main__":
    sys.exit(main())
