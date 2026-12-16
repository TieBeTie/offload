"""offload for PyTorch modules: `manage(modules, vram_budget)` keeps as many of them on the card as the budget holds,
loads the next one ahead from the history of their uses and sends away the one whose absence costs the least.

    with predictive_offloading.manage(pipe, vram_budget=2 << 30):
        image = pipe("a fox in the snow", num_inference_steps=1, guidance_scale=0.0).images[0]

A module is one unit. Its weights wait in pinned host memory; a load copies them to the card on a stream of its own,
on the library's loader thread, and an unload only drops the card's copy: nothing travels back.
"""
import contextlib
import os

import torch
from accelerate.hooks import ModelHook, add_hook_to_module, remove_hook_from_module

import predictive_offloading_core


def _bytes(module):
    return sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))


class _Hook(ModelHook):
    """Before the forward the module's unit is waited for; Diffusers reads `execution_device` to place its inputs."""

    def __init__(self, managed, unit):
        self.managed, self.unit = managed, unit

    @property
    def execution_device(self):
        return self.managed.device

    def pre_forward(self, module, *args, **kwargs):
        self.managed.acquire(self.unit)
        return args, kwargs

    def post_forward(self, module, output):
        self.managed.release()
        return output


class Managed:
    def __init__(self, modules, vram_budget, device="cuda", held=(), history=None, **cfg):
        """`held`: names of modules that get no hook on their forward and are held by name instead (`hold`): models
        whose `generate` calls their parts directly. `history`: a file that keeps what a run learned (load times,
        pauses, the delays after signals) for the next one: read here if it is there, written by `close`. It is of
        these modules in this order."""
        self.history = history
        if history is not None and os.path.exists(history):
            with open(history, encoding="utf-8") as f:
                cfg["history"] = f.read()
        if hasattr(modules, "components"):  # a Diffusers pipeline
            modules = {k: v for k, v in modules.components.items() if isinstance(v, torch.nn.Module)}
        self.names, self.modules = list(modules), list(modules.values())
        self.device, self.batch, self.guard = torch.device(device), 0, None
        sizes = [_bytes(m) for m in self.modules]
        # each module's tensors and their pinned host copies, which stay the only copy while the module is away
        self.tensors = [list(m.parameters()) + list(m.buffers()) for m in self.modules]
        self.host = [[t.data.cpu().pin_memory() for t in ts] for ts in self.tensors]
        for ts, hs in zip(self.tensors, self.host):
            for t, h in zip(ts, hs):
                t.data = h
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        if max(sizes) > vram_budget:
            raise ValueError(f"the largest module takes {max(sizes)} bytes, the budget is {vram_budget}")
        self.core = predictive_offloading_core.Offload([(s, 0) for s in sizes], [vram_budget], self._load, self._unload, **cfg)
        self.notifier = self.core.notifier()
        self.hooked = [m for n, m in zip(self.names, self.modules) if n not in held]
        for unit, module in enumerate(self.modules):
            if self.names[unit] not in held:
                add_hook_to_module(module, _Hook(self, unit))

    def _load(self, unit):
        if self.stream is None:
            return
        with torch.cuda.stream(self.stream):
            for t, h in zip(self.tensors[unit], self.host[unit]):
                t.data = h.to(self.device, non_blocking=True)
        self.stream.synchronize()  # the load is over when it returns: its time is what the planner measures

    def _unload(self, unit):
        for t, h in zip(self.tensors[unit], self.host[unit]):
            t.data = h

    def acquire(self, unit):
        """The use of a module: whatever this thread held is let go first, so it may leave to make room."""
        self.release()
        self.guard = self.notifier.wait(unit, self.batch)

    def release(self):
        if self.guard is not None:
            self.guard.release()
            self.guard = None

    @contextlib.contextmanager
    def hold(self, name):
        """The module is on the card inside the block, whatever of it is called there."""
        self.acquire(self.names.index(name))
        try:
            yield self.modules[self.names.index(name)]
        finally:
            self.release()

    def signal(self, kind=0):
        """Something that comes before a use (a prompt is being typed): the planner learns what follows it."""
        self.notifier.signal(kind)

    def done(self):
        """One request is over: the next uses are another batch, and the gap between them is learned."""
        self.release()
        self.batch += 1

    def resident(self):
        return [n for i, n in enumerate(self.names) if self.core.resident(i)]

    def facts(self):
        return [dict(f, name=self.names[f["unit"]]) for f in self.core.facts()]

    def close(self):
        self.release()
        learned = self.core.close()
        if self.history is not None and learned is not None:
            with open(self.history, "w", encoding="utf-8") as f:
                f.write(learned)
        for module in self.hooked:
            remove_hook_from_module(module)
        for unit in range(len(self.modules)):
            self._unload(unit)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


manage = Managed
