<span class="wan-scene-style wan-scene-math wan-scene-grid wan-offloading"></span>

# predictive-offloading

Can several networks that do not all fit in video memory answer as fast as if they did?

```math
\underbrace{0.55\ \mathrm s}_{\text{this library, }1.7\text{ to }2.1\ \mathrm{GiB}}\quad\text{against}\quad\underbrace{1.95\ \mathrm s}_{\text{Diffusers model offload, }1.71\ \mathrm{GiB}}\qquad\text{for an image, with two more models on the same card.}
```

![median latency at about the same peak video memory, one panel per model](bench/results/three-models.png)

| Memory manager | Peak, GiB | Median, s | Image, s | Speech, s | Caption, s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diffusers: all on the card | 3.95 | 0.40 | 0.49 | 0.81 | 0.25 |
| Diffusers: model offload, two models resident | 2.61 | 0.66 | 1.93 | 0.78 | 0.26 |
| Diffusers: model offload | 1.71 | 0.99 | 1.95 | 1.20 | 0.70 |
| Diffusers: leaf group offload | 0.61 | 0.77 | 0.79 | 1.18 | 0.65 |
| **predictive-offloading**, budget 1.65 GiB | 1.87 | 0.48 | 0.57 | 0.85 | 0.26 |
| **predictive-offloading**, budget 2.0 GiB | 2.39 | 0.53 | 0.63 | 0.85 | 0.26 |
| **predictive-offloading**, budget 2.2 GiB | 2.85 | 0.47 | 0.59 | 0.82 | 0.24 |
| **predictive-offloading**, budget 2.6 GiB | 3.03 | 0.33 | 0.30 | 0.70 | 0.26 |
| **predictive-offloading**, budget 3.0 GiB | 3.54 | 0.30 | 0.29 | 0.80 | 0.25 |
| **predictive-offloading**, budget 3.4 GiB | 3.93 | 0.40 | 0.52 | 0.82 | 0.28 |

SD-Turbo (an image, 512×512, 1 step), Whisper small (10 s of speech) and BLIP base (a caption), fp16, 60 requests in a
random order, one run of each on an RTX 4060 Laptop 8 GB, Diffusers 0.35.2: [bench/](bench). The budget counts
weights, the peak also what is computed: three runs at 1.65 GiB peaked at 1.71, 1.87 and 2.07 GiB, and the chart shows
their mean. Leaf group offload needs a third of the memory: the library trades memory for
speed. An image at 2.6 and 3.0 GiB comes faster than with everything on the card, which is not explained.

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

Text encoder and UNet of an image model; the plan is timed by `cargo run --release --example plan_time` for 3
resources. It grows faster than their number squared (209 µs for 30, 17.8 ms for 300). No learned predictor was compared.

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

## Use

```rust
let offload = Offload::start(cfg, resources, Arc::new(backend))?; // backend: load, unload, headroom
let mut n = offload.notifier();                                   // one per thread
n.notify(Event::Signal(SPEECH_STARTED));
let guard = n.wait(WHISPER, batch)?;                              // waits only if it is not there yet
```

The library is Rust. The comparison with Diffusers runs through a binding kept with the benchmark,
[bench/python/](bench/python).

## Limits

- The bundled device backend is CUDA only.
- One card, one run of each mode in the measurement above.
- Below the size of the largest network the budget cannot be held: the peak is that network.
- Used in one application so far (Daimo); the API may change.
