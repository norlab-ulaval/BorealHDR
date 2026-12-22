"""Check the images that emulator_threads.py saved for the bundled sample.

Usage: check_demo.py <repository> <demo output directory>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SAMPLE = "backpack_2023-09-25-15-05-03"
METHODS = {
    "fixed": "ae-fixed",
    "30%": "ae-classical-30",
    "50%": "ae-classical-50",
    "70%": "ae-classical-70",
    "Shim": "ae-shim",
    "Zhang": "ae-zhang",
    "Kim": "ae-kim",
}
CYCLES = 9  # emulator_threads.py leaves out the last of the 10 cycles


def read_exposures(folder):
    """Return the exposure times (ms) that the AE method asked for."""
    lines = (folder / "times_images_left.txt").read_text().splitlines()
    return [float(line.split()[2]) for line in lines]


def check_outputs(result):
    """Return the exposure times of each method, or None where files miss."""
    exposures = {}
    for name, folder in METHODS.items():
        path = result / folder
        if not (path / "times_images_left.txt").is_file():
            print(f"[demo] {name:6s} no output")
            exposures[name] = None
            continue
        sizes = set()
        count = 0
        for camera in ("images_left", "images_right"):
            for file in sorted((path / camera).glob("*.png")):
                image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
                sizes.add(image.shape)
                count += 1
        values = read_exposures(path)
        good = count == 2 * CYCLES and sizes == {(1200, 1920, 3)}
        print(f"[demo] {name:6s} {count} images, exposure times (ms): "
              + " ".join(f"{v:.2f}" for v in values))
        exposures[name] = values if good else None
    return exposures


def cross_bracket_error(emulator_class, camera):
    """Emulate each bracket from its neighbours; RMSE in % of 4095 DN.

    The brackets are 45 ms apart and the camera moves, so this includes the
    image motion that the static test sequences of the paper do not have.
    """
    emulator = emulator_class(camera, "radiance", "closer_least_sat", True)
    names = [sorted(p.name for p in (camera / str(b)).iterdir())
             for b in emulator.bracketing_values]
    rows = []
    for cycle in range(min(len(n) for n in names)):
        emulator.update_image_list([n[cycle] for n in names])
        for target, exposure in enumerate(emulator.bracketing_values):
            real = emulator.get_bracket_image(target).astype(float)
            for source in (target - 1, target + 1):
                if not 0 <= source < len(names):
                    continue
                image, _ = emulator.radiance_emulation(exposure, source)
                raw = emulator.get_bracket_image(source).astype(float)
                rows.append((source > target,
                             np.sqrt(np.mean((image - real) ** 2)) / 40.95,
                             np.sqrt(np.mean((raw - real) ** 2)) / 40.95))
    return np.array(rows)


def main():
    """Print the measurements and one result line."""
    repo, work = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(repo / "scripts"))
    from classes.class_image_emulator import Image_Emulator

    exposures = check_outputs(work / "emulated_images" / SAMPLE)
    complete = all(v is not None for v in exposures.values())
    ordered = complete and (exposures["30%"][-1] < exposures["50%"][-1]
                            < exposures["70%"][-1])
    print(f"[demo] all 7 methods complete: {complete}; "
          f"final exposure 30% < 50% < 70%: {ordered}")

    rows = cross_bracket_error(Image_Emulator,
                               repo / "data_sample" / SAMPLE / "camera_left")
    better = True
    for higher, label in ((1, "next longer"), (0, "next shorter")):
        part = rows[rows[:, 0] == higher]
        emulated, raw = np.median(part[:, 1]), np.median(part[:, 2])
        better = better and emulated < raw
        print(f"[demo] bracket emulated from the {label} one: median RMSE "
              f"{emulated:.2f} % (without emulation {raw:.2f} %)")
    passed = complete and ordered and better
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
