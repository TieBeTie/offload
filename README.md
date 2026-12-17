<span class="wan-scene-style wan-scene-math wan-scene-grid wan-offloading"></span>

# predictive-offloading

**Predictive** and **adaptive** offloading for **any** neural network.

In general, can the next use of **any** neural network be **predicted** well enough to load it in advance?

On three models, yes. Against Diffusers model offload at about the same peak video memory they answer

```math
\underbrace{3.4\times}_{\text{SD-Turbo}}\qquad\underbrace{1.6\times}_{\text{Whisper small}}\qquad\underbrace{2.7\times}_{\text{BLIP base}}\qquad\text{faster.}
```

![median latency at about the same peak video memory, one panel per model](bench/results/three-models.png)

The three share one card, see [the measurement](docs/benchmark.md).

## Goal

Choose a plan of loads and evictions that makes the uses wait as little as possible.

```math
\min_{\mathrm{plan}}\ \sum_{\text{uses of }r}\Delta t_{\rm wait}(r)
\quad\text{under}\quad
\sum_{r\ \text{resident}}B(r)\le B_{\rm RAM},\ B_{\rm VRAM},\qquad
\mathrm{active}(r)\Rightarrow\text{we do not evict}.
```

The order of the uses is not known in advance, so the library **predicts** the next use **from the history** and **adapts** as the load changes.

## Why heuristics?

```math
\begin{aligned}
&\Delta t_{\rm load}(r)\sim\Delta t_{\rm compute}(r),\quad 56\sim36\ \mathrm{ms},\ 177\sim233\ \mathrm{ms}&&\text{A network is loaded in about as long as it is computed,}\\
&\Delta t_{\rm decide}\ll\Delta t_{\rm load}(r)&&\text{so a decision must cost far less than a load.}\\
&\Delta t_{\rm plan}=3.9\ \mu\mathrm s&&\text{One plan of the rules takes microseconds,}\\
&P(r)\ \text{is counted, not inferred}&&\text{so a network may replace it only if it is as cheap.}
\end{aligned}
```

Measured on the text encoder and UNet of SD-Turbo, the plan for 3 resources. No learned predictor was compared.

## Model

Consider the resources of several networks. A resource is a block of weights, and the library is not told which network it belongs to.

```math
\underbrace{\mathcal R}_{\text{resources}},\qquad
\underbrace{B(r)}_{\text{bytes of }r},\qquad
\underbrace{\Delta t_{\rm load}(r)}_{\text{measured load of }r},\qquad
\mathrm{SSD}\rightleftarrows\mathrm{RAM}\rightleftarrows\mathrm{VRAM}.
```

Now consider the history of the uses of a resource. It has two stages, **calibration** from a saved run at the start, then **adaptation** as old gaps fade.

```math
\underbrace{g_1,\ldots,g_k}_{\text{gaps between uses}},\qquad
\underbrace{s}_{\text{time since the last use}},\qquad
\underbrace{\omega_i}_{\text{weight of }g_i,\ \text{halves with age}}.
```

```math
\underbrace{P(r)=\frac{\sum_{s\lt g_i\le s+\Delta t_{\rm load}(r)}\omega_i}{\sum_{g_i\gt s}\omega_i+1}}_{\text{chance of a use while }r\text{ would be loading}}.
```

The delays from a **custom signal** (start of speech) to a use are gaps too, so the library **learns** which resources follow it.

Now consider what is lost when a resource is absent.

```math
\underbrace{\Delta t_{\rm lead}(r)=\Delta t_{\rm load}(r)\,\bigl(1+\mathrm{miss}(r)\bigr)}_{\text{load it is trusted with}},\qquad
\underbrace{L(r)=P(r)\,\Delta t_{\rm lead}(r)}_{\text{expected wait}},
```

Here $`\mathrm{miss}(r)`$ counts the uses that found $`r`$ evicted.

## Rules

| <span class="wan-offload-methods">Method / source</span> | Context → computation | Idea |
| :--- | :--- | :--- |
| **Forecast**<br>[chance.rs](src/chance.rs) | $`\displaystyle\begin{aligned}&\text{Consider the gaps }g_i\text{ and the load }\Delta t_{\rm load}(r).\\&\underbrace{\text{hold for a set time}}_{\text{was}}\ \mapsto\ \underbrace{P(r)}_{\text{now}}\end{aligned}`$ | **No constant** says how long a network stays. The history of its uses does. |
| **Preload**<br>[planner.rs](src/planner.rs) | $`\displaystyle L(r)\gt \mathrm{price}\bigl(B(r)\bigr)\ \Rightarrow\ \mathrm{acquire}(r)`$ | The price is the loss of what would have to leave. Memory with room costs nothing. |
| **Eviction**<br>[policy.rs](src/policy.rs) | $`\displaystyle\mathrm{evict}=\arg\min_{E:\ \sum_{r\in E}B(r)\ge\mathrm{need}}\ \sum_{r\in E}L(r)`$ | Taken by the least $`L(r)/B(r)`$, then what the others make needless stays. Among equals the farthest next use leaves first. |
| **Order**<br>[planner.rs](src/planner.rs) | $`\displaystyle\mathrm{use}(r)\ \mapsto\ \mathrm{signal\ to\ every}\ r'\ne r`$ | The delay from the use of one resource to the use of another is **learned** as any signal's. |
| **Miss**<br>[planner.rs](src/planner.rs) | $`\displaystyle\mathrm{miss}(r)\mapsto\mathrm{miss}(r)+1`$ | A miss must not repeat, so the resource leaves later and is loaded earlier. |
| **Copy**<br>[cuda.rs](src/cuda.rs) | $`\displaystyle\underbrace{\text{pinned RAM}}_{\text{copy stream}}\xrightarrow{\text{event}}\underbrace{\mathrm{VRAM}}_{\text{compute stream waits}}`$ | The host never blocks on a copy. Feature `cuda`. |

## Others

| <span class="wan-offload-methods">Method / source</span> | Context → computation | Difference |
| :--- | :--- | :--- |
| [Diffusers: group offloading](https://huggingface.co/docs/diffusers/optimization/memory#group-offloading) | Consider the blocks of one diffusion model. A group of a set size is loaded before its computation. | The size is **set by hand**, for one model. Here **from measurements**, for **any** number of them. |
| [Strata](https://github.com/Niko1221/Strata) | Consider the experts of a MoE model. The most used stay on the GPU, the CPU computes the rest. | An application for MoE LLMs. Here a library that **does not know** what a resource is. |

Strata was not measured.

## Use

```rust
let offload = Offload::start(cfg, resources, Arc::new(backend))?; // backend: load, unload, headroom
let mut n = offload.notifier();                                   // one per thread
n.notify(Event::Signal(SPEECH_STARTED));
let guard = n.wait(WHISPER, batch)?;                              // waits only if it is not there yet
```

The library is Rust. A Python binding exists only for the comparison with Diffusers, in [bench/python/](bench/python).

## Limits

- The bundled device backend is CUDA only.
- One card, one run of each mode in the measurement above.
- The budget counts weights. What a request computes comes on top, 0.63 GiB for an image.
- Diffusers leaf group offload makes an image as fast in half the memory.
- Used in one application so far (Daimo). The API may change.
