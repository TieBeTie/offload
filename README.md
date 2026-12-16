# offload

What to load, where and when, when the networks do not all fit in memory. A Rust library.

The unit is whatever you load and unload as one piece: a block of weights, a graph, a whole model. You give each
unit's size and pool (RAM, a card) and the code that loads and unloads it. The library decides the rest.

## How it decides

- **Forecast.** From the gaps between a unit's uses, and from signals to uses (start of speech), it estimates the
  chance that the unit is needed within its own measured load time.
- **Preload.** A unit is loaded ahead when that chance, or a known order (`Event::Next`), says so.
- **Eviction.** When memory is short, the unit with the lowest expected wait per byte leaves first. A unit in use
  never leaves.
- **Misses.** A unit that was sent away and then needed weighs more from then on.

## Use

```rust
let offload = Offload::start(cfg, units, Arc::new(backend))?; // backend: load, unload, headroom
let mut n = offload.notifier();                               // one per thread

n.notify(Event::Signal(SPEECH_STARTED));                      // the planner learns what follows
n.prefetch(WHISPER);                                          // wanted now
let guard = n.wait(WHISPER, batch)?;                          // blocks only if it is not there yet
// compute; the unit stays while `guard` lives
```

`backend` is your own code (`owners`) or the bundled CUDA copier (feature `cuda`).

## Compared with others

| | offload | [Diffusers group offloading](https://huggingface.co/docs/diffusers/optimization/memory) | [Strata](https://github.com/Niko1221/Strata) |
|---|---|---|---|
| Kind | library, any network | part of Diffusers | application for MoE LLMs |
| What stays in memory | forecast from measured gaps and loads | group size set by hand | most used experts, learned on the go |
| Several different networks | one shared plan | per module | no |

No side-by-side speed measurements were made.

## Limits

- A preload helps only if its signal comes earlier than the load takes.
- The bundled device backend is CUDA only.
- Used in one application so far, private, the API may change.
