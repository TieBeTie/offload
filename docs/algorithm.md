<span class="wan-scene-style wan-scene-math wan-scene-grid wan-offloading"></span>

# The algorithm

Consider everything a computation needs in memory. We call each piece a resource.

```math
\underbrace{\mathcal R}_{\text{resources}}
=\underbrace{\mathcal R_W}_{\text{weights}}
\cup\underbrace{\mathcal R_{\rm state}}_{\text{KV, decoder state}}
\cup\underbrace{\mathcal R_x}_{\text{working buffers}}
\cup\underbrace{\mathcal R_{\rm data}}_{\text{inputs, latents}}
\cup\underbrace{\mathcal R_{\rm code}}_{\text{libraries, compiled graphs}}
```

A resource has a size and a measured load time, and it moves between three tiers.

```math
\underbrace{B(r)}_{\text{bytes}},\qquad
\underbrace{\Delta t_{\rm load}(r)}_{\text{measured}},\qquad
\mathrm{SSD}\rightleftarrows\mathrm{RAM}\rightleftarrows\mathrm{VRAM}
```

## If the order were known

Consider the computation as a graph whose nodes use resources.

```math
\underbrace{G=(V,E)}_{\text{computations and dependencies}},\qquad
\underbrace{v_1,\ldots,v_N}_{\text{execution order}},\qquad
\underbrace{\mathcal R_i\subseteq\mathcal R}_{\text{resources of }v_i}
```

Then the plan is simple, each resource starts loading one load time before its node.

```math
t_{\rm start}(r)=t_{\rm use}(r)-\Delta t_{\rm load}(r),\qquad
\text{evict the }r\text{ whose next use is farthest}
```

## The order is not known

Inside one network the order repeats. Between requests it does not, nobody knows when the user will speak.

```math
t_{\rm use}(r)\ \text{unknown}\quad\Longrightarrow\quad
\underbrace{P(r)}_{\text{chance that }r\text{ is used while it would be loading}}
```

So the library counts, for each resource, the gaps between its uses.

```math
P(r)=\frac{\sum_{s\lt g_i\le s+\Delta t_{\rm load}(r)}\omega_i}{\sum_{g_i\gt s}\omega_i+1}
```

| Factor | Meaning |
| :--- | :--- |
| $`g_i`$ | a gap between two uses of $`r`$ seen before |
| $`s`$ | the time since its last use |
| numerator | the gaps that would end while $`r`$ is loading, so loading now is just in time |
| denominator | the gaps that can still happen, longer than $`s`$ |
| $`+1`$ | the next gap, not seen yet, so with little history the chance stays below certainty |
| $`\omega_i`$ | the weight of a gap, 1 for the newest and halving with age, so the estimate follows the load |

## The graph is learned

A use of one resource is a signal to every other, and the delay to their use is a gap like any other.

```math
\mathrm{use}(r)\ \mapsto\ \mathrm{signal\ to\ every}\ r'\ne r,\qquad
P(r')=\max\bigl(P_{\rm own}(r'),\ \max_{\text{open signals}}P_{\rm signal}(r')\bigr)
```

This is how the execution order comes back without being declared. The caller may add signals of its own, such as the start of speech.

## What a resource is worth

Consider a resource that is absent when it is used. The use waits for its load.

```math
\underbrace{L(r)}_{\text{expected wait}}
=\underbrace{P(r)}_{\text{chance}}\cdot
\underbrace{\Delta t_{\rm load}(r)}_{\text{wait if absent}}\cdot
\underbrace{\bigl(1+\mathrm{miss}(r)\bigr)}_{\text{trust lost}}
```

A miss is a use that found $`r`$ evicted. A resource nothing announces in time collects misses and then stays in memory, so the first block of a network needs no rule of its own.

```math
\underbrace{L(r)\gt\mathrm{price}\bigl(B(r)\bigr)\ \Rightarrow\ \text{load }r}_{\text{price is the loss of what must leave}},\qquad
\underbrace{\text{evict by the least }L(r)/B(r)}_{\text{when memory is short}}
```

## Two stages

```math
\underbrace{\text{history of the last run}}_{\text{calibration, at the start}}
\ \longrightarrow\
\underbrace{\omega_i\ \text{halve with age}}_{\text{adaptation, while running}}
```

The saved history holds the load times, the gaps, the delays after signals and the misses.

## Why not a network

```math
\underbrace{\Delta t_{\rm plan}=3.9\ \mu\mathrm s}_{\text{one decision}}
\ \ll\
\underbrace{\Delta t_{\rm load}(r)\sim 50\ \mathrm{ms}}_{\text{what it decides about}}
```

A learned predictor may replace $`P(r)`$. The counted one predicts well enough and costs microseconds, so the library uses it.
