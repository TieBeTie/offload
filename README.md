<span class="wan-scene-style wan-scene-math wan-scene-grid wan-offloading"></span>

# offload

What to load, where and when, when the networks do not all fit in memory. The notation is that of
[wan-dit-lab, Offloading](https://github.com/TieBeTie/wan-dit-lab/blob/main/docs/research/mvp1/Offloading.md).

## Context

Consider the resources of several networks: a block of weights, a graph, a whole model.

```math
\underbrace{\mathcal R}_{\text{resources}},\qquad
\underbrace{B(r)}_{\text{bytes of }r},\qquad
\underbrace{\Delta t_{\rm load}(r)=\Delta t_{\rm prepare}(r)+\Delta t_{\rm transfer}(r)}_{\text{measured load of }r},
```

```math
\mathrm{SSD}\rightleftarrows\mathrm{RAM}\rightleftarrows\mathrm{VRAM},\qquad
\underbrace{\sum_{r\in\mathcal R}B(r)\gt B_{\rm RAM}}_{\text{they do not fit in the budget}}.
```

Unlike [wan-dit-lab](https://github.com/TieBeTie/wan-dit-lab), the order of the nodes is not known in advance: when
the user speaks or which tool a model calls is not a graph $`G`$.

## Goal

Choose a plan of loads and evictions that makes the uses wait as little as possible.

```math
\min_{\mathrm{plan}}\ \sum_{\text{uses of }r}\Delta t_{\rm wait}(r)
\quad\text{under}\quad
\sum_{r\ \text{resident}}B(r)\le B_{\rm RAM},\ B_{\rm VRAM},\qquad
\mathrm{active}(r)\Rightarrow\text{we do not evict}.
```

The library does not solve this problem exactly: it follows the rules below.

## Model

Consider the history of the uses of a resource.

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
| **Eviction**<br>[policy.rs](src/policy.rs) | $`\displaystyle\mathrm{evict}=\arg\min_{r:\ \neg\mathrm{active}(r)}\frac{L(r)}{B(r)}`$ | Among equals the farthest next use leaves first, as in the shared cache of wan-dit-lab. |
| **Miss**<br>[planner.rs](src/planner.rs) | $`\displaystyle\mathrm{miss}(r)\mapsto\mathrm{miss}(r)+1`$ | A miss must not repeat: the resource leaves later and is loaded earlier. |
| **Copy**<br>[cuda.rs](src/cuda.rs) | $`\displaystyle\underbrace{\text{pinned RAM}}_{\text{copy stream}}\xrightarrow{\text{event}}\underbrace{\mathrm{VRAM}}_{\text{compute stream waits}}`$ | The host never blocks on a copy. Feature `cuda`. |

## Use

```rust
let offload = Offload::start(cfg, resources, Arc::new(backend))?; // backend: load, unload, headroom
let mut n = offload.notifier();                                   // one per thread

n.notify(Event::Signal(SPEECH_STARTED));                          // the planner learns what follows
n.prefetch(WHISPER);                                              // wanted now
let guard = n.wait(WHISPER, batch)?;                              // waits only if it is not there yet
// compute: active(r) while `guard` lives
```

## Others

| <span class="wan-offload-methods">Method / source</span> | Context → computation | Difference |
| :--- | :--- | :--- |
| [Diffusers: group offloading](https://huggingface.co/docs/diffusers/optimization/memory#group-offloading) | Consider the blocks of one diffusion model. A group of a set size is loaded before its computation. | The size is set by hand, for one model. Here from measurements, for several. |
| [Strata](https://github.com/Niko1221/Strata) | Consider the experts of a MoE model. The most used stay on the GPU, the CPU computes the rest. | An application for MoE LLMs. Here a library that does not know what a resource is. |

No side-by-side speed measurements were made.

## Observations

```math
\underbrace{\Delta t_{\rm load}(\mathrm{Whisper})=3.7\ \mathrm s\gt 1.1\ \mathrm s,\quad
\Delta t_{\rm load}(\mathrm{Zoey})=0.7\ \mathrm s\gt 0.1\ \mathrm s}_{\text{Daimo log, 2026-12-13: load against the lead of the signal, 752 and 241 uses}}.
```

A signal that comes later than the load takes cannot bring a resource back in time, so these two stay resident while
the microphone is on.

## Limits

- The bundled device backend is CUDA only.
- Used in one application so far (Daimo); the API may change.
