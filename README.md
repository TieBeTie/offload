<span class="wan-scene-style wan-scene-math wan-scene-grid wan-offloading"></span>

# predictive-offloading

Can several networks that do not all fit in video memory answer as fast as if they did?

```math
\underbrace{0.52\ \mathrm s}_{\text{this library}}\quad\text{against}\quad\underbrace{1.67\ \mathrm s}_{\text{Diffusers model offload}}\qquad\text{at}\qquad\underbrace{1.71\ \mathrm{GiB}}_{\text{peak VRAM of both}},\qquad\underbrace{0.48\ \mathrm s}_{\text{all on the card, }3.02\ \mathrm{GiB}}.
```

![latency against peak VRAM](bench/results/latency-vs-vram.png)

| Memory manager | Peak VRAM, GiB | Median latency, s | p90, s |
| :--- | ---: | ---: | ---: |
| Diffusers: everything on the card | 3.02 | 0.48 | 0.52 |
| Diffusers: model offload | 1.71 | 1.67 | 1.79 |
| Diffusers: sequential offload | 0.61 | 1.34 | 1.56 |
| Diffusers: group offload, block | 1.05 | 1.01 | 1.16 |
| Diffusers: group offload, leaf | 0.61 | 0.74 | 0.95 |
| **predictive-offloading**, budget 1.65 GiB | 1.71 | 0.52 | 0.67 |
| **predictive-offloading**, budget 1.8 GiB | 2.39 | 0.50 | 0.63 |
| **predictive-offloading**, budget 2.3 GiB | 2.40 | 0.37 | 0.47 |
| **predictive-offloading**, budget 2.5 GiB | 3.02 | 0.48 | 0.55 |

SD-Turbo fp16, 512×512, 1 step, 30 requests with pauses of 1.5 to 4 s, a signal 1 s before each, the first 5 dropped,
RTX 4060 Laptop 8 GB, Diffusers 0.35.2. One run of each: [bench/](bench), `python bench/all.py 1.65 1.8 2.3 2.5`.

The row at 2.3 GiB is faster than everything on the card. This is not explained: the UNet stage alone took 0.12 s
against 0.23 s, and no second run was made.

Diffusers' leaf group offload needs less memory (0.61 GiB at 0.74 s): the library trades memory for speed and does
not beat it on both.

## Goal

Choose a plan of loads and evictions that makes the uses wait as little as possible.

```math
\min_{\mathrm{plan}}\ \sum_{\text{uses of }r}\Delta t_{\rm wait}(r)
\quad\text{under}\quad
\sum_{r\ \text{resident}}B(r)\le B_{\rm RAM},\ B_{\rm VRAM},\qquad
\mathrm{active}(r)\Rightarrow\text{we do not evict}.
```

The order of the uses is not known in advance: when the user speaks or which tool a model calls is not a graph.
The library does not solve the problem exactly: it predicts the next use from the history and follows the rules below.

## Why heuristics?

```math
\begin{aligned}
&\Delta t_{\rm load}(r)\sim\Delta t_{\rm compute}(r):\ 56\sim36\ \mathrm{ms},\ 177\sim233\ \mathrm{ms}&&\text{A network is loaded in about as long as it is computed,}\\
&\Delta t_{\rm decide}\ll\Delta t_{\rm load}(r)&&\text{so a decision must cost far less than a load.}\\
&\Delta t_{\rm plan}=3.9\ \mu\mathrm s&&\text{One plan of the rules takes microseconds:}\\
&P(r)\ \text{is counted, not inferred}&&\text{a network may replace it only if it is as cheap.}
\end{aligned}
```

Text encoder and UNet of the run above; the plan is timed by `cargo run --release --example plan_time` for 3
resources. It grows faster than their number squared (209 µs for 30, 17.8 ms for 300). No learned predictor was compared.

## Use

```python
from predictive_offloading import manage

m = manage(pipe, vram_budget=1.65 * 2**30)   # a Diffusers pipeline or a dict of modules
m.signal()                                   # a request is coming: what follows a signal is learned
image = pipe(prompt, num_inference_steps=1, guidance_scale=0.0).images[0]
```

```rust
let offload = Offload::start(cfg, resources, Arc::new(backend))?; // backend: load, unload, headroom
let mut n = offload.notifier();                                   // one per thread
n.notify(Event::Signal(SPEECH_STARTED));
let guard = n.wait(WHISPER, batch)?;                              // waits only if it is not there yet
```

The Python module is built from [python/](python): `cargo build --release`, then copy `predictive_offloading_core.dll` to
`predictive_offloading_core.pyd` (`.so` on Linux).

## Model

Consider the resources of several networks: a block of weights, a graph, a whole model.

```math
\underbrace{\mathcal R}_{\text{resources}},\qquad
\underbrace{B(r)}_{\text{bytes of }r},\qquad
\underbrace{\Delta t_{\rm load}(r)}_{\text{measured load of }r},\qquad
\mathrm{SSD}\rightleftarrows\mathrm{RAM}\rightleftarrows\mathrm{VRAM}.
```

Now consider the history of the uses of a resource.

```math
\underbrace{g_1,\ldots,g_k}_{\text{gaps between uses}},\qquad
\underbrace{s}_{\text{time since the last use}},\qquad
\underbrace{\omega_i}_{\text{weight of }g_i,\ \text{halves with age}}.
```

```math
\underbrace{P(r)=\frac{\sum_{s\lt g_i\le s+\Delta t_{\rm load}(r)}\omega_i}{\sum_{g_i\gt s}\omega_i+1}}_{\text{chance of a use while }r\text{ would be loading}}.
```

The delays from a signal (start of speech) to a use are gaps too, so the library learns which resources follow it.

Now consider what is lost when a resource is absent.

```math
\underbrace{\Delta t_{\rm lead}(r)=\Delta t_{\rm load}(r)\,\bigl(1+\mathrm{miss}(r)\bigr)}_{\text{load it is trusted with}},\qquad
\underbrace{L(r)=P(r)\,\max\bigl(0,\ \Delta t_{\rm lead}(r)-\Delta t_{\rm slack}(r)\bigr)}_{\text{expected wait}},
```

where $`\mathrm{miss}(r)`$ counts the uses that found $`r`$ evicted by the plan, and $`\Delta t_{\rm slack}(r)`$ is how
long after the first block of its model $`r`$ is used (0 for the first block).

## Rules

| <span class="wan-offload-methods">Method / source</span> | Context → computation | Idea |
| :--- | :--- | :--- |
| **Forecast**<br>[chance.rs](src/chance.rs) | $`\displaystyle\begin{aligned}&\text{Consider the gaps }g_i\text{ and the load }\Delta t_{\rm load}(r).\\&\underbrace{\text{hold for a set time}}_{\text{was}}\ \mapsto\ \underbrace{P(r)}_{\text{now}}\end{aligned}`$ | No constant says how long a network stays. The history of its uses does. |
| **Preload**<br>[planner.rs](src/planner.rs) | $`\displaystyle L(r)\gt \mathrm{price}\bigl(B(r)\bigr)\ \Rightarrow\ \mathrm{acquire}(r)`$ | The price is the loss of what would have to leave; memory with room costs nothing. |
| **Eviction**<br>[policy.rs](src/policy.rs) | $`\displaystyle\mathrm{evict}=\arg\min_{E:\ \sum_{r\in E}B(r)\ge\mathrm{need}}\ \sum_{r\in E}L(r)`$ | Taken by the least $`L(r)/B(r)`$, then what the others make needless stays. Among equals the farthest next use leaves first. |
| **Order**<br>[planner.rs](src/planner.rs) | $`\displaystyle\mathrm{use}(r)\ \mapsto\ \mathrm{signal\ to\ every}\ r'\ne r`$ | The delay from the use of one resource to the use of another is learned as any signal's. |
| **Miss**<br>[planner.rs](src/planner.rs) | $`\displaystyle\mathrm{miss}(r)\mapsto\mathrm{miss}(r)+1`$ | A miss must not repeat: the resource leaves later and is loaded earlier. |
| **Copy**<br>[cuda.rs](src/cuda.rs) | $`\displaystyle\underbrace{\text{pinned RAM}}_{\text{copy stream}}\xrightarrow{\text{event}}\underbrace{\mathrm{VRAM}}_{\text{compute stream waits}}`$ | The host never blocks on a copy. Feature `cuda`. |

## Others

| <span class="wan-offload-methods">Method / source</span> | Context → computation | Difference |
| :--- | :--- | :--- |
| [Diffusers: group offloading](https://huggingface.co/docs/diffusers/optimization/memory#group-offloading) | Consider the blocks of one diffusion model. A group of a set size is loaded before its computation. | The size is set by hand, for one model. Here from measurements, for several. |
| [Strata](https://github.com/Niko1221/Strata) | Consider the experts of a MoE model. The most used stay on the GPU, the CPU computes the rest. | An application for MoE LLMs. Here a library that does not know what a resource is. |

Strata was not measured.

## Observations

```math
\underbrace{\Delta t_{\rm load}(\mathrm{Whisper})=3.7\ \mathrm s\gt 1.1\ \mathrm s,\quad
\Delta t_{\rm load}(\mathrm{Zoey})=0.7\ \mathrm s\gt 0.1\ \mathrm s}_{\text{Daimo log, 2026-12-13: load against the lead of the signal, 752 and 241 uses}}.
```

A signal that comes later than the load takes cannot bring a resource back in time, so these two stay resident while
the microphone is on.

## Limits

- The bundled device backend is CUDA only.
- One model, one card, one run of each mode in the measurement above.
- Below the size of the largest network the budget cannot be held: the peak is that network.
- Used in one application so far (Daimo); the API may change.
