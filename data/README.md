# Data placement

Datasets and derived videos are not committed to this repository.

The default scripts currently expect these ten UCF101 samples under:

```text
../Codec/data/generalization_videos/ucf101_test10/
```

Required filenames include:

```text
01_applyeyemakeup.mp4
02_applylipstick.mp4
04_babycrawling.mp4
05_balancebeam.mp4
07_baseballpitch.mp4
10_benchpress.mp4
```

Most scripts expose `--video` or `--videos`, so another local path can be passed
without copying data into the repository. `run_end_to_end_ab.py` currently uses
its built-in four-sample table and should be edited or extended when evaluating
a different dataset.

`probe_chain_reuse.py` and `benchmark_optimized_reuse.py` invoke FFmpeg to create
strict `I + P1 + P2 + P3 + P4` clips under `outputs/ipppp_clips/`. Those clips are
generated artifacts and are ignored by Git.
