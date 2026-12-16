# The measurement

Three models share one card. They are SD-Turbo (an image, 512×512, 1 step), Whisper small (10 s of speech) and BLIP base (a
caption), fp16. 60 requests in a random order with pauses of 1.5 to 4 s, a signal 1 s before each, the first 12
dropped. RTX 4060 Laptop 8 GB, Diffusers 0.35.2. One run of each row unless said. The script is [bench/mixed.py](../bench/mixed.py),
results in [bench/results/](../bench/results).

![median latency at about the same peak video memory, one panel per model](../bench/results/three-models.png)

| Memory manager | Peak, GiB | Median, s | Image, s | Speech, s | Caption, s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diffusers, all on the card | 3.95 | 0.40 | 0.49 | 0.81 | 0.25 |
| Diffusers, model offload, two models resident | 2.61 | 0.66 | 1.93 | 0.78 | 0.26 |
| Diffusers, model offload | 1.71 | 0.99 | 1.95 | 1.20 | 0.70 |
| Diffusers, leaf group offload | 0.61 | 0.77 | 0.79 | 1.18 | 0.65 |
| **predictive-offloading**, budget 1.65 GiB | 1.87 | 0.48 | 0.57 | 0.85 | 0.26 |
| **predictive-offloading**, budget 2.0 GiB | 2.39 | 0.53 | 0.63 | 0.85 | 0.26 |
| **predictive-offloading**, budget 2.2 GiB | 2.85 | 0.47 | 0.59 | 0.82 | 0.24 |
| **predictive-offloading**, budget 2.6 GiB | 3.03 | 0.33 | 0.30 | 0.70 | 0.26 |
| **predictive-offloading**, budget 3.0 GiB | 3.54 | 0.30 | 0.29 | 0.80 | 0.25 |
| **predictive-offloading**, budget 3.4 GiB | 3.93 | 0.40 | 0.52 | 0.82 | 0.28 |

## What the table does not say

- The budget counts weights, the peak also what is computed. Three runs at 1.65 GiB peaked at 1.71, 1.87 and 2.07 GiB, and
  the chart shows their mean. The peak exceeds the budget by 0.06 to 0.65 GiB, and why it varies is not found.
- Leaf group offload needs a third of the memory. The library trades memory for speed and does not beat it on both.
- An image at 2.6 and 3.0 GiB comes faster than with everything on the card (0.30 against 0.49 s). At 3.4 GiB, where
  nothing is evicted, it does not (0.52 s). Not explained.
- In a second run that begins with the history of the first, the mean of the first 12 requests went 0.76 → 0.52 s at
  3.0 GiB, 0.80 → 0.75 s at 2.6 GiB, and did not change at 1.65 and 2.0 GiB.
- The plan takes 3.9 µs for 3 resources (`cargo run --release --example plan_time`) and grows faster than their number
  squared, 209 µs for 30 and 17.8 ms for 300.
