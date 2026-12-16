# offload: several networks in too little memory

## Context

```math
\begin{aligned}
&\mathcal U=\{u_1,\ldots,u_n\},&&\text{consider units: a block of weights, a graph or a whole model,}\\
&b_u,\ \ell_u,&&\text{each with a size in bytes and a measured load time,}\\
&\sum_{u\in\mathcal U}b_u>M,&&\text{and all of them together do not fit in the memory of the pool,}\\
&w_u\ge0,&&\text{so a use of an absent unit waits for its load.}
\end{aligned}
```

## Goal

Decide what stays in memory and what to load ahead, so that uses wait as little as possible.

```math
\min_{\text{loads, unloads}}\ \sum_{\text{uses}}w_u
\quad\text{subject to}\quad
\sum_{u\ \text{resident}}b_u\le M,\qquad
\underbrace{u\ \text{in use}\Rightarrow u\ \text{resident}}_{\text{a unit in use never leaves}}.
```

The library does not solve this problem exactly. It follows the rules below.

## Model

```math
\underbrace{s}_{\text{time since the last use}},\quad
\underbrace{g_1,\ldots,g_k}_{\text{past gaps between uses}},\quad
\underbrace{\omega_i}_{\text{weight of a gap, halves with age}},
```

```math
\underbrace{p_u=\frac{\sum_{s<g_i\le s+\ell_u}\omega_i}{\sum_{g_i>s}\omega_i+1}}_{\text{chance of a use while the unit would be loading}},\qquad
\underbrace{m_u}_{\text{misses: sent away, then needed}},\quad
\underbrace{\sigma_u}_{\text{slack after the first block of its model}}.
```

The same estimate is applied to the delays from a signal (start of speech) to a use.

Now consider what we lose if a unit is absent.

```math
\underbrace{\lambda_u=\ell_u\,(1+m_u)}_{\text{trusted load time}},\qquad
\underbrace{L_u=p_u\,\max(0,\ \lambda_u-\sigma_u)}_{\text{expected wait, seconds}}.
```

For a use known from the order of the graph, the loss is the trusted load time if the use is near, and zero if there is time to reload.

## Rules

| Transformation | Context → computation | Idea |
| :--- | :--- | :--- |
| Group size set by hand<br>$`\mapsto`$ **forecast** | $`\displaystyle\begin{gathered}g_i,\ \ell_u\ \text{are measured}\\ \mapsto\ p_u\end{gathered}`$ | No constant says how long to keep a network. The history does. |
| Load at the use<br>$`\mapsto`$ **preload** | $`\displaystyle L_u>\mathrm{price}(b_u)\ \Rightarrow\ \mathrm{load}(u)`$ | The price is the loss of what would have to leave. Free memory costs nothing. |
| Evict the oldest<br>$`\mapsto`$ **loss per byte** | $`\displaystyle\mathrm{leave}=\arg\min_u\frac{L_u}{b_u}`$ | Among equals the farthest next use leaves first, as in Bélády. |
| One miss like another<br>$`\mapsto`$ **penalty** | $`\displaystyle m_u\mapsto m_u+1`$ | A miss must not repeat. |

## Use

```rust
let offload = Offload::start(cfg, units, Arc::new(backend))?; // backend: load, unload, headroom
let mut n = offload.notifier();                               // one per thread

n.notify(Event::Signal(SPEECH_STARTED));                      // the planner learns what follows
n.prefetch(WHISPER);                                          // wanted now
let guard = n.wait(WHISPER, batch)?;                          // blocks only if it is not there yet
// compute, the unit stays while `guard` lives
```

`backend` is your own code (`owners`) or the bundled CUDA copier (feature `cuda`).

## Others

| Library | Context → computation | Difference |
| :--- | :--- | :--- |
| [Diffusers group offloading](https://huggingface.co/docs/diffusers/optimization/memory) | Consider the blocks of one diffusion model. A group of a chosen size is loaded before its computation. | The size is set by hand. Here the load is decided from measurements, for several networks at once. |
| [Strata](https://github.com/Niko1221/Strata) | Consider the experts of a MoE model. The most used ones stay on the GPU, the CPU computes the rest. | An application for MoE LLMs. Here a library that does not know what a unit is. |

No side-by-side speed measurements were made.

## Observations

```math
\underbrace{\ell_{\rm Whisper}=3.7\ \mathrm s\ >\ 1.1\ \mathrm s}_{\text{load against the lead of the signal}},\qquad
\underbrace{\ell_{\rm Zoey}=0.7\ \mathrm s\ >\ 0.1\ \mathrm s}_{\text{Daimo log, 2026-12-13, 752 and 241 uses}}.
```

A signal that comes later than the load takes cannot bring an unloaded network back in time. With these two it is better to keep them resident while the microphone is on.

## Limits

- The bundled device backend is CUDA only.
- Used in one application so far (Daimo), private, the API may change.
