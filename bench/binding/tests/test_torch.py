"""predictive_offloading.manage: modules move to the card for their forward and back when the budget is short, the results
are those of the plain modules, and a Diffusers pipeline sees the card as its execution device."""
import json, os, tempfile, unittest
import torch
from torch import nn
import predictive_offloading


def linear(seed):
    torch.manual_seed(seed)
    return nn.Linear(1024, 1024).half()  # 2 MB of weights


def size(m):
    return sum(p.numel() * p.element_size() for p in m.parameters())


class Torch(unittest.TestCase):
    def test_a_forward_gives_the_plain_result_from_the_card(self):
        a, x = linear(0), torch.ones(1, 1024).half()
        want = linear(0).cuda()(x.cuda()).cpu()
        with predictive_offloading.manage({"a": a}, vram_budget=64 << 20) as m:
            got = a(x.cuda())
            self.assertEqual(got.device.type, "cuda")
            self.assertTrue(torch.equal(got.cpu(), want))
            self.assertEqual(m.resident(), ["a"])

    def test_a_short_budget_holds_one_module_at_a_time(self):
        a, b, x = linear(0), linear(1), torch.ones(1, 1024).half().cuda()
        with predictive_offloading.manage({"a": a, "b": b}, vram_budget=size(a) + 1024) as m:
            for _ in range(3):
                a(x)
                self.assertEqual(m.resident(), ["a"])
                b(x)
                self.assertEqual(m.resident(), ["b"])
            self.assertEqual(next(a.parameters()).device.type, "cpu")

    def test_room_for_both_keeps_both(self):
        a, b, x = linear(0), linear(1), torch.ones(1, 1024).half().cuda()
        with predictive_offloading.manage({"a": a, "b": b}, vram_budget=64 << 20) as m:
            for _ in range(3):
                a(x), b(x)
            self.assertEqual(m.resident(), ["a", "b"])
            loads = [f for f in m.facts() if f["kind"] == "loaded"]
            self.assertEqual(len(loads), 2)

    def test_a_module_larger_than_the_budget_runs_as_blocks(self):
        """2026-12-17: the comparison gave the UNet to the planner whole, so the budget could not go under its size.
        Split into blocks, a module passes through a budget that holds one of them."""
        model, x = nn.Sequential(linear(0), linear(1), linear(2)), torch.ones(1, 1024).half()
        want = nn.Sequential(linear(0), linear(1), linear(2)).cuda()(x.cuda()).cpu()
        with predictive_offloading.manage({"m": model}, vram_budget=size(model[0]) + 1024, block_bytes=size(model[0])) as m:
            self.assertEqual(m.names, ["m/0", "m/1", "m/2"])
            for _ in range(3):
                self.assertTrue(torch.equal(model(x.cuda()).cpu(), want))
                self.assertEqual(m.resident(), ["m/2"])
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_a_list_of_modules_is_never_a_block(self):
        """2026-12-17, SD-Turbo: `resnets` of a UNet block fitted the block size and became a unit, but a ModuleList is
        never called, so nothing loaded it and its weights met the card's input on the host."""
        class Tower(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([linear(0), linear(1)])
                self.head = nn.Sequential(linear(2), linear(3), linear(4))

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return self.head(x)

        model, x = Tower(), torch.ones(1, 1024).half().cuda()
        with predictive_offloading.manage({"m": model}, vram_budget=3 * size(model.layers[0]) + 1024, block_bytes=2 * size(model.layers[0])) as m:
            self.assertEqual(m.names, ["m/layers/0", "m/layers/1", "m/head/0", "m/head/1", "m/head/2"])
            self.assertEqual(model(x).device.type, "cuda")

    def test_a_module_run_as_blocks_still_tells_where_its_inputs_go(self):
        """2026-12-17, SD-Turbo with blocks of 128 MiB: the VAE was divided, had no hook of its own, and Diffusers,
        which asks a pipeline's first module for the device of the inputs, sent the prompt's tokens to the host."""
        model = nn.Sequential(linear(0), linear(1))
        with predictive_offloading.manage({"m": model}, vram_budget=64 << 20, block_bytes=size(model[0])):
            self.assertEqual(model._hf_hook.execution_device.type, "cuda")
        self.assertFalse(hasattr(model, "_hf_hook"))

    def test_the_modules_are_plain_again_after_the_block(self):
        a = linear(0)
        with predictive_offloading.manage({"a": a}, vram_budget=64 << 20):
            a(torch.ones(1, 1024).half().cuda())
        self.assertFalse(hasattr(a, "_hf_hook"))
        self.assertEqual(next(a.parameters()).device.type, "cpu")

    def test_weights_wait_in_pinned_memory_and_never_travel_back(self):
        """Trace 2026-12-16: a load from pageable memory ran at 1.5 GiB/s against 9 GiB/s of Diffusers, and each
        unload copied the weights back although the host still had them."""
        a, b, x = linear(0), linear(1), torch.ones(1, 1024).half().cuda()
        with predictive_offloading.manage({"a": a, "b": b}, vram_budget=size(a) + 1024):
            a(x)
            b(x)  # a leaves
            host = a.weight.data
            self.assertTrue(host.is_pinned(), "the host copy is pinned")
            address = host.data_ptr()
            a(x)
            b(x)  # a leaves again
            self.assertEqual(a.weight.data.data_ptr(), address, "the same host copy, not a new one from the card")

    def test_a_load_is_over_when_it_returns(self):
        """The planner measures a load by its return, so the copy must not still be in flight then."""
        big = nn.Linear(8192, 8192).half()  # 128 MB
        with predictive_offloading.manage({"big": big}, vram_budget=1 << 30) as m:
            big(torch.ones(1, 8192).half().cuda())
            took = [f["took_s"] for f in m.facts() if f["kind"] == "loaded"][0]
            self.assertGreater(took, 0.002, "128 MB cannot cross in under 2 ms: the copy was not waited for")

    def test_the_weights_are_the_same_after_many_trips(self):
        a, b, x = linear(0), linear(1), torch.ones(1, 1024).half().cuda()
        want = linear(0).weight.clone()
        with predictive_offloading.manage({"a": a, "b": b}, vram_budget=size(a) + 1024):
            for _ in range(5):
                a(x), b(x)
        self.assertTrue(torch.equal(a.weight.detach().cpu(), want))

    def test_a_held_module_is_on_the_card_through_calls_that_pass_its_forward_by(self):
        """A model whose `generate` calls its parts and not its own forward (Whisper) is held by name for the call."""
        class Parts(nn.Module):
            def __init__(self):
                super().__init__()
                self.first, self.second = linear(0), linear(1)
        whole, other, x = Parts(), linear(2), torch.ones(1, 1024).half().cuda()
        with predictive_offloading.manage({"whole": whole, "other": other}, vram_budget=size(whole) + 1024, held=["whole"]) as m:
            other(x)
            self.assertEqual(m.resident(), ["other"])
            with m.hold("whole"):
                self.assertEqual(m.resident(), ["whole"])
                y = whole.second(whole.first(x))  # no forward of `whole` itself
                self.assertEqual(y.device.type, "cuda")
            other(x)
            self.assertEqual(m.resident(), ["other"], "let go at the end of the hold")

    def test_the_history_is_a_file_read_at_the_start_and_written_at_the_end(self):
        path = os.path.join(tempfile.mkdtemp(), "history.json")
        x = torch.randn(4, 1024, dtype=torch.half, device="cuda")
        for run in (1, 2):
            a = linear(1)
            with predictive_offloading.manage({"a": a}, 10 * size(a), history=path):
                a(x)
            with open(path) as f:
                self.assertEqual(len(json.load(f)["units"][0]["loads"]), run, "each run adds its load to the last one's")

    def test_what_the_computation_took_is_known_at_the_start_of_the_next_run(self):
        """2026-12-17: the first image of a run raised the peak above the budget, the planner had not seen its
        activations yet. They are measured in one run and kept in the history for the next."""
        path = os.path.join(tempfile.mkdtemp(), "history.json")
        a = linear(1)
        with predictive_offloading.manage({"a": a}, 10 * size(a), history=path) as m:
            big = torch.empty(8 << 20, dtype=torch.uint8, device="cuda")  # what a computation holds at a use
            a(torch.randn(4, 1024, dtype=torch.half, device="cuda"))
            took = m.beside
            del big
        self.assertGreaterEqual(took, 8 << 20)
        with predictive_offloading.manage({"a": linear(1)}, 10 * size(a), history=path) as m:
            self.assertEqual(m.beside, took, "known before the first use")

    def test_a_module_larger_than_the_budget_is_refused(self):
        with self.assertRaises(ValueError):
            predictive_offloading.manage({"a": linear(0)}, vram_budget=1024)


if __name__ == "__main__":
    unittest.main()
