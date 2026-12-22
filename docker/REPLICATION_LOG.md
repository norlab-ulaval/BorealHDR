---
venue: IROS
year: 2024
repo: norlab-ulaval__BorealHDR
url: https://github.com/norlab-ulaval/BorealHDR
commit: 042befa
paper: "Exposing the Unseen: Exposure Time Emulation for Offline Benchmarking of Vision Algorithms"
languages: Python
ros: none
upstream_docker: "Dockerfile works (docker/Dockerfile, unpinned: OpenCV 5.1.0, NumPy 2.2.6); the script needs a display"
replication_files: docker/Dockerfile.demo, docker/Dockerfile.demo.dockerignore, docker/demo/run_demo.bash, docker/demo/check_demo.py, docker/demo/fetch_excerpts.py, docker/demo/feature_benchmark.py
base_image: ubuntu:22.04
gpu_required: "no"
data: "bundled sample (10 cycles, 1920x1200) and downloaded excerpts of 30 of the 61 public sequences (left camera, 19 cycles each, 2.1 GB, 960x600)"
demo: unmodified emulator_threads.py with the seven auto-exposure methods on the bundled sample, then a check of the saved images and of the emulation between brackets
run_command: "docker build -f docker/Dockerfile.demo -t borealhdr:demo . && docker run --rm borealhdr:demo"
result: partial
result_detail: "Emulator and all 7 auto-exposure methods run on the bundled sample (demo PASS); Fig. 4 benchmark on 30 public sequences FAILs its criterion: median grid coverage 29-42 % (paper 66-74 %), and 70% and Kim are not the worst methods; the paper's full-resolution images, SIFT settings, static test sequences and reference trajectories are not public"
fixes: "Xvfb for the TkAgg backend; own parameters.yaml with the method names that the code accepts; pinned packages; https instead of http in the dataset links; Zhang's weights recomputed for 960x600 images (the code assumes 1920x1200); own SIFT benchmark"
image_size: 1.45 GB
build_minutes: 6
work_minutes: 150
date: "2026-12-22"
---

## Summary

BorealHDR emulates the image that a camera would have taken at any exposure time, from recordings at six bracketed exposure times (1 to 32 ms), so that automatic-exposure (AE) methods can be compared offline. The repository has the emulator, seven AE methods and a 10-cycle sample. All of it runs, unmodified, on the sample.

The paper's numbers could not be reproduced. The scripts of its three experiments are not in the repository. The SIFT benchmark of Fig. 4 was rewritten and run on excerpts of 30 public sequences. It fails the criterion set beforehand, both in the values and in the order of the methods. The result is **partial**.

## Repository

- `scripts/emulator_threads.py`: closed loop of emulation and AE, one thread per method.
- `scripts/classes/`: the emulator (`class_image_emulator.py`), the AE methods (`class_auto_exposure_methods.py`), display and saving.
- `data_sample/`: 10 bracketing cycles of `backpack_2023-09-25-15-05-03`, stereo, 1920x1200, 12 bits.
- The README asks to clone `IROS2024`, which is a tag. Compared with `master` only the README differs (four links of small sequences removed), so `master` (042befa) has the paper's code. The other branches (`TFR2024`, `covariance_AE`, `differentiable`, `timestamp_emulation`) are later work.
- There are no issues or pull requests, open or closed.

What the paper needs and the repository or the dataset does not have:

| Paper | Missing |
| --- | --- |
| Fig. 3, emulation error (median RMSE 0.21 %, maximum 1.78 %) | The five static test sequences. The paper says they come with the dataset; the README has no link. |
| Fig. 4, SIFT coverage and matches | The script and its SIFT and matching settings. |
| Fig. 5 and 6, stereo visual odometry | The odometry script and the lidar reference trajectories and maps. The 25 archives whose file lists were read hold only `camera_left`, `camera_right`, `gnss`, `imu` and `lidar`. |
| All | The full-resolution images. The README says that the public version is compressed and that the full one is available on request. |

## Steps

1. **Paper.** The values of Fig. 4 were measured on the page rendered at 600 dpi. This gives 67.4 %, 66.1 % and 676 where the text says 67.3 %, 66.0 % and 674.
2. **Criterion**, written before the first run and not changed. With SIFT set as in the first author's public `visualize_features.py` ([norlab_scripts](https://github.com/norlab-ulaval/norlab_scripts), 6000 features, contrast threshold 0.04, 20 x 20 grid) and a ratio test at 0.75:
   - A: median grid coverage of each method within 10 points of Fig. 4a;
   - B: 70% and Kim have the two lowest medians of coverage;
   - C: fixed has the highest median number of matches;
   - D: 70% and Kim have fewer matches than fixed, 50% and Zhang.

   PASS needs all four. The absolute number of matches is reported and not judged, because the paper does not give its matching rule.
3. **Upstream Dockerfile.** It builds unchanged (31 min on a very slow connection; an earlier attempt was stopped by our own time limit). The default command of the README then fails without a display: `ImportError: Cannot load backend 'TkAgg'`, even with `save`. With a copy of the script that selects Agg, the seven methods run in that image with OpenCV 5.1.0 and NumPy 2.2.6, and six of them end at the same exposure times as in the demo image (Kim is random, see below).
4. **Demo image.** Pinned packages of early 2024, Xvfb, non-root user, about 1 minute. The first build failed on a network timeout of pip; the final one was built from the public index.
5. **Data.** The README's links use http, and the server refuses connections on port 80. With https they work (checked for all 61 links with a ranged GET; a HEAD request gets 403, probably because the links are signed for GET). The server accepts byte ranges, so `fetch_excerpts.py` reads 4 cycles from the start and 15 consecutive cycles from the middle of 30 sequences, evenly spaced over the list. The archives of 25 September have an extra top folder, which made the first version of the script stop.
6. **Zhang fails on the public data.** The first benchmark run stopped with `ValueError: operands could not be broadcast together with shapes (2304000,) (576000,)`. The public images have 960x600 pixels, and `class_auto_exposure_methods.py:309` fixes the weights for `1200*1920`. The unmodified `emulator_threads.py` gives the same error on a downloaded sequence. The benchmark recomputes the weights with the class's own function. The same change inside the class (compute the weights when the image size differs from the stored one) was tested later: the method then completes the downloaded sequence, and its exposure times on the bundled sample do not change.
7. **Benchmark.** The repository's emulator and AE classes run in closed loop on each excerpt. Fixed is calibrated on the first four cycles of the sequence, as in the paper. The other methods settle on the first image of the window (at most 15 steps). Three cycles of warm-up are left out and 12 are measured: 360 images and 330 pairs per method. A first pass with the 12 sequences then available also failed all four checks; the remaining 18 were added because 30 had been planned.

## Result

Demo on the bundled sample (runs 2 and 3; the same lines in both):

```
[demo] fixed  18 images, exposure times (ms): 4.00 6.32 8.17 9.70 11.00 11.00 11.00 11.00 11.00
[demo] 30%    18 images, exposure times (ms): 4.00 4.68 5.21 5.63 5.97 6.24 6.46 6.66 6.87
[demo] 50%    18 images, exposure times (ms): 4.00 6.32 8.17 9.70 11.00 12.13 13.11 13.98 14.83
[demo] 70%    18 images, exposure times (ms): 4.00 7.96 11.16 13.91 16.32 18.47 20.39 22.15 23.85
[demo] Shim   18 images, exposure times (ms): 4.00 3.95 3.91 3.87 3.81 3.76 3.71 3.67 3.65
[demo] Zhang  18 images, exposure times (ms): 4.00 6.32 7.00 7.77 8.57 9.28 9.95 10.24 10.68
[demo] Kim    18 images, exposure times (ms): 4.00 3.32 4.72 5.43 6.13 6.20 6.20 6.30 6.23
[demo] all 7 methods complete: True; final exposure 30% < 50% < 70%: True
[demo] bracket emulated from the next longer one: median RMSE 5.05 % (without emulation 12.04 %)
[demo] bracket emulated from the next shorter one: median RMSE 6.57 % (without emulation 12.04 %)
[demo] RESULT: PASS
```

Run 1 was identical except for Kim, which ended at 5.40 ms.

Fig. 4 benchmark, 30 sequences, medians. Two runs gave identical tables (the benchmark fixes the random seed):

| Method | Coverage, ours (%) | Paper, Fig. 4a (%) | Matches, ours | Paper, Fig. 4b |
| --- | --- | --- | --- | --- |
| fixed | 33.6 | 72.6 | 379 | 674 |
| 30% | 30.2 | 73.1 | 220 | 545 |
| 50% | 39.6 | 74.3 | 427 | 657 |
| 70% | 41.6 | 67.3 | 456 | 492 |
| Shim | 29.2 | 72.6 | 256 | 509 |
| Zhang | 33.9 | 72.3 | 312 | 615 |
| Kim | 37.8 | 66.0 | 367 | 487 |

```
[bench] A grid medians within 10 points of Fig. 4a: FAIL
[bench] B 70% and Kim have the two lowest grid medians: FAIL
[bench] C fixed has the highest median number of matches: FAIL
[bench] D 70% and Kim have fewer matches than fixed, 50% and Zhang: FAIL
[bench] RESULT: FAIL
```

**Why it differs.** Three things were tried after the failure, as diagnostics only:

| Change | Coverage, 7 methods (%) | Matches | Checks A to D |
| --- | --- | --- | --- |
| None (criterion) | 29.2 to 41.6 | 220 to 456 | all FAIL |
| No Bayer conversion before SIFT | 32.2 to 43.2 | 272 to 496 | all FAIL |
| No Bayer conversion, contrast threshold 0.01 | 79.2 to 89.8 | 1162 to 1526 | all FAIL |

- The SIFT contrast threshold decides the level of the coverage: the paper's 66 to 74 % lies between the two settings. The paper does not give it.
- The order of the methods does not follow the paper with any setting. Kim has the lowest coverage in the paper and the highest here with the lower threshold.
- The public images are monochrome: in the four images checked, the four planes of the Bayer pattern have equal means within 0.3 %. The code still converts them as Bayer images. This costs up to about 3 points of coverage.
- Resolution alone does not explain the gap. The bundled sample reduced to 960x600 did not lose coverage in six of the seven methods (for 50%: 77.5 % at 1920x1200, 88.0 % reduced). This is one grass scene, with 5 images per method.
- Short windows may favour Kim, whose exploration is the reason that the paper gives for its poor result. Isolated jumps to 0.5 ms were seen in three of the first 12 sequences. Would whole sequences change the order? Not tested.

**Emulation error.** The paper's 0.21 % cannot be checked without the static sequences. As a substitute, each bracket was emulated from its neighbour in the 30 excerpts: the median RMSE is 5.89 % from the next longer bracket and 5.84 % from the next shorter one, against 13.11 % without emulation (2850 pairs each; largest value 34.53 %). These values include the camera motion in 45 ms or more and the saturated pixels, so they are not comparable with the paper's.

**Findings about the code**

- The README lists `manual-0`, `gradient-0`, `ewg-0` and `softperc-0`; the code accepts `fixed-0`, `shim-0`, `kim-0` and `zhang-0`. With `softperc-0` the thread stops with `Method softperc not implemented!`, and the program still ends with exit code 0 if another method in the list is valid. With only invalid names it ends with 1, because the plot finds no output folder.
- The TkAgg line (`emulator_threads.py:12`) is not needed for `save`: without it the script runs with no display and gives the same exposure times.
- `parameters.yaml` has `show` as the default; the README says `save`.
- Kim's method is not repeatable: the restarts of its Gaussian process (`class_auto_exposure_methods.py:237`) use an unseeded random generator. On the same sample it ended at 5.40 and 6.23 ms, and at 3.88 ms in the upstream image. With `random_state=0` in the `GaussianProcessRegressor` call, three runs gave identical exposure times. The paper presents offline testing as entirely reproducible.
- The paper selects the longer bracket if less than 1 % of its pixels are saturated. The code (`class_image_emulator.py:117-123`) defines that threshold and does not use it: it takes the shorter bracket whenever the longer one has more saturated pixels.
- Fixed is described as calibrated for 50 % brightness. The code allows four steps with a small gain (`class_auto_exposure_methods.py:109,138`), so on the sample it stops at 11.0 ms while the 50% method is still rising at 14.8 ms.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/norlab-ulaval__BorealHDR.git
cd norlab-ulaval__BorealHDR
docker build -f docker/Dockerfile.demo -t borealhdr:demo .

# Demo on the bundled sample, about 1 minute
docker run --rm borealhdr:demo

# Fig. 4 benchmark: 2.1 GB of excerpts, then about 5 minutes on 3 cores.
# <data> and <results> must be writable by user 1000.
docker run --rm -v <data>:/data borealhdr:demo \
    python3 docker/demo/fetch_excerpts.py /data 30
docker run --rm -e OPENBLAS_NUM_THREADS=1 \
    -v <data>:/data:ro -v <results>:/results borealhdr:demo \
    python3 docker/demo/feature_benchmark.py /data /results
```

For the diagnostics add `-e GRAY=direct` and `-e CONTRAST=0.01`, with a new `<results>` folder for each.

## Limitations / notes

- Excerpts, not whole sequences: 19 of 279 to 1559 cycles in each. Fig. 4c (share of whole trajectories above a number of matches) was therefore not compared.
- 30 of the 61 sequences of the README; the paper uses 55 and does not list them.
- The SIFT settings come from a script that the first author published in October 2024, after the paper. They may not be the paper's.
- Stereo visual odometry (Fig. 5 and 6) was not attempted: it would need an own odometry and an own lidar SLAM.
- All containers ran with `--cpus=3`, one at a time except for one short overlap; builds had no compilation. No GPU was used.
- Questions for the authors: Which SIFT and matching settings does Fig. 4 use, and on which image resolution? Where are the five static test sequences and the reference trajectories?

## Reviewer note (2026-12-22)

- Result `partial` confirmed. The authors' code runs unmodified on their sample, but the comparison with Fig. 4 is our own benchmark on short excerpts of lower-resolution images, with SIFT settings that the paper does not give. Its FAIL shows that Fig. 4 cannot be reproduced from what is public; it is not evidence against the paper's ranking.
- Checked: the medians of coverage and matches of all four benchmark runs, recomputed from the stored per-image values; the criterion was written at 19:36, before the first run at 20:45; `SATURATION_THRESHOLD` is defined and not used in `class_image_emulator.py`; the weights of Zhang's method are fixed for 1200 x 1920 images.
