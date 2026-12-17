# The measurement

Three models share one card. They are SD-Turbo (an image, 512×512, 1 step), Whisper small (10 s of speech) and BLIP base (a
caption), fp16. 60 requests in a random order with pauses of 1.5 to 4 s, a signal 1 s before each, the first 12
dropped. In the second before each request 64 MiB are copied to the card over and over, in every mode, so that no mode meets a card that
slowed down in the pause. RTX 4060 Laptop 8 GB, Diffusers 0.35.2. One run of each row unless said. The script is [bench/run.py](../bench/run.py),
results in [bench/results/](../bench/results).

![median latency at about the same peak video memory, one panel per model](../bench/results/three-models.png)

| Memory manager | Peak, GiB | Median, s | Image, s | Speech, s | Caption, s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diffusers, leaf group offload | 0.61 | 0.44 | 0.50 | 0.51 | 0.27 |
| Diffusers, model offload | 1.71 | 0.50 | 1.57 | 0.52 | 0.33 |
| Diffusers, model offload, the other two resident | 2.61 | 0.58 | 1.70 | 0.60 | 0.21 |
| Diffusers, all on the card | 3.95 | 0.23 | 0.23 | 0.32 | 0.11 |
| **predictive-offloading**, blocks of 128 MiB, budget 0.5 GiB of weights | 1.11 | 0.28 | 0.52 | 0.32 | 0.13 |
| **predictive-offloading**, blocks of 128 MiB, budget 1.0 GiB of weights | 1.63 | 0.28 | 0.46 | 0.32 | 0.12 |
| **predictive-offloading**, blocks of 128 MiB, budget 1.7 GiB in all, the second run | 1.83 | 0.28 | 0.34 | 0.33 | 0.11 |
| **predictive-offloading**, whole modules, budget 1.65 GiB of weights | 1.87 | 0.32 | 0.43 | 0.40 | 0.12 |
| **predictive-offloading**, whole modules, budget 2.0 GiB of weights | 2.39 | 0.29 | 0.41 | 0.31 | 0.11 |
| **predictive-offloading**, whole modules, budget 3.4 GiB of weights | 3.93 | 0.22 | 0.29 | 0.32 | 0.11 |

## What the table does not say

- The row "in all, the second run" is of 2026-12-17. Its budget counts what is computed too, and the run began with
  what the run before it learned. The other rows of the library are older, of a first run, their budget counts weights. The
  rows of Diffusers were not measured again that day.

- The laptop card slows down in the pauses. With everything on the card an image takes 0.49 s after an idle pause and
  0.23 s after a copy, so a manager that loads ahead looked faster than it is until every mode got the same copy.
- The budget counts weights, the peak also what is computed, about 0.63 GiB for an image.
- Leaf group offload makes an image as fast as the library does, in half the memory. The library is ahead on speech
  and the caption, whose moment no code of a model tells.
- On blocks an image is twice slower than with everything on the card. About 550 uses of 900 found their block not
  loaded yet.
- Model offload made an image in 0.99 s in an earlier run and in 1.57 s here. Not explained.
- The plan takes 3.9 µs for 3 resources (`cargo run --release --example plan_time`) and grows faster than their number
  squared, 209 µs for 30 and 17.8 ms for 300.
