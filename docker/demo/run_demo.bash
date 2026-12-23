#!/usr/bin/env bash
# Runs the unmodified scripts/emulator_threads.py on the bundled sample with all
# seven AE methods of the paper, saves the images, then checks the output.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="${DEMO_OUT:-$(mktemp -d)}"
mkdir -p "$work/run"

# emulator_threads.py reads ../parameters.yaml relative to the working
# directory, so the demo's own copy goes beside an empty run directory.
cat > "$work/parameters.yaml" <<YAML
EMULATION:
  exposure_time_init: 4.0
  dataset_folder: "$repo/data_sample/"
  experiment: "backpack_2023-09-25-15-05-03"
  depth_emulated_imgs: 8
  emulated_in_color: True
  automatic_exposure_techniques: [fixed-0, classical-30, classical-50, classical-70, shim-0, zhang-0, kim-0]
  save_or_show_emulated_imgs: "save"
  save_path: "$work/emulated_images/"
YAML

cd "$work/run"
xvfb-run -a python3 "$repo/scripts/emulator_threads.py"
python3 "$repo/docker/demo/check_demo.py" "$repo" "$work"
