"""offload for PyTorch modules: `manage(modules, vram_budget)` keeps as many of them on the card as the budget holds
beside what the computation itself takes there,
loads the next one ahead from the history of their uses and sends away the one whose absence costs the least.

    with predictive_offloading.manage(pipe, vram_budget=2 << 30):
        image = pipe("a fox in the snow", num_inference_steps=1, guidance_scale=0.0).images[0]

A module is one unit, or with `block_bytes` its blocks are: a module larger than that is given to the planner as its
children, and theirs, down to blocks no larger than it. The planner does not know what a model is. Its weights wait in pinned host memory; a load copies them to the card on a stream of its own,
on the library's loader thread, and an unload only drops the card's copy: nothing travels back.
"""
import json
import contextlib
import os

import torch
from accelerate.hooks import ModelHook, add_hook_to_module, remove_hook_from_module

import predictive_offloading_core


def _bytes(module):
    return sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))


def _blocks(name, module, block_bytes):
    """The module as (name, block) pairs: itself if it is small enough or cannot be divided (it has no children with
    weights, or weights of its own beside them), otherwise the blocks of its children, in their order. A list of
    modules is always divided once a block size is given, whatever its size."""
    children = [(n, c) for n, c in module.named_children() if _bytes(c)]
    own = any(True for _ in module.parameters(recurse=False)) or any(True for _ in module.buffers(recurse=False))
    listed = block_bytes is not None and isinstance(module, (torch.nn.ModuleList, torch.nn.ModuleDict))  # never called itself: only its members are
    if not listed and (block_bytes is None or _bytes(module) <= block_bytes or not children or own):
        return [(name, module)]
    return [pair for n, c in children for pair in _blocks(f"{name}/{n}", c, block_bytes)]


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


class _Place(ModelHook):
    """On a module run as blocks: it holds no unit, and only tells Diffusers where the inputs go."""

    def __init__(self, managed):
        self.managed = managed

    @property
    def execution_device(self):
        return self.managed.device


class Managed:
    def __init__(self, modules, vram_budget, device="cuda", held=(), history=None, block_bytes=None, **cfg):
        """`held`: names of modules that get no hook on their forward and are held by name instead (`hold`): models
        whose `generate` calls their parts directly. `history`: a file that keeps what a run learned (load times,
        pauses, the delays after signals) for the next one: read here if it is there, written by `close`. It is of
        these modules in this order. `block_bytes`: a module larger than this is managed as its blocks, each a unit named
        `module/child/...`, so the budget may be smaller than the module."""
        self.history, known = history, 0
        if history is not None and os.path.exists(history):
            with open(history, encoding="utf-8") as f:
                cfg["history"] = f.read()
            known = json.loads(cfg["history"]).get("beside", 0)
        if hasattr(modules, "components"):  # a Diffusers pipeline
            modules = {k: v for k, v in modules.components.items() if isinstance(v, torch.nn.Module)}
        whole = modules
        modules = dict(pair for n, m in modules.items() for pair in _blocks(n, m, None if n in held else block_bytes))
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
        # the weights on the card now, and the most the computation was seen to take beside them: out of the budget
        self.sizes, self.on_card, self.beside = sizes, 0, known
        if max(sizes) > vram_budget:
            raise ValueError(f"the largest module takes {max(sizes)} bytes, the budget is {vram_budget}")
        self.core = predictive_offloading_core.Offload([(s, 0) for s in sizes], [vram_budget], self._load, self._unload, **cfg)
        self.core.other(0, self.beside)  # what the last run saw the computation take: known before the first use
        self.notifier = self.core.notifier()
        self.hooked = [m for n, m in zip(self.names, self.modules) if n not in held]
        for unit, module in enumerate(self.modules):
            if self.names[unit] not in held:
                add_hook_to_module(module, _Hook(self, unit))
        for name, module in whole.items():
            if name not in modules and name not in held:  # divided: its blocks carry the units
                add_hook_to_module(module, _Place(self))
                self.hooked.append(module)

    def _load(self, unit):
        if self.stream is None:
            return
        with torch.cuda.stream(self.stream):
            for t, h in zip(self.tensors[unit], self.host[unit]):
                t.data = h.to(self.device, non_blocking=True)
        self.stream.synchronize()  # the load is over when it returns: its time is what the planner measures
        self.on_card += self.sizes[unit]

    def _unload(self, unit):
        moved = self.tensors[unit] and self.tensors[unit][0].data.device.type == "cuda"
        for t, h in zip(self.tensors[unit], self.host[unit]):
            t.data = h
        if moved:
            self.on_card -= self.sizes[unit]

    def _measure(self):
        """What the card holds beside the weights, at a use: the budget is of both, so the planner is told."""
        if self.stream is None:
            return
        beside = torch.cuda.memory_allocated(self.device) - self.on_card
        if beside > self.beside:
            self.beside = beside
            self.core.other(0, beside)

    def acquire(self, unit):
        """The use of a module: whatever this thread held is let go first, so it may leave to make room."""
        self.release()
        self._measure()
        self.guard = self.notifier.wait(unit, self.batch)

    def release(self):
        if self.guard is not None:
            self._measure()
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
                f.write(json.dumps(dict(json.loads(learned), beside=self.beside)))
        for module in self.hooked:
            remove_hook_from_module(module)
        for unit in range(len(self.modules)):
            self._unload(unit)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


manage = Managed
