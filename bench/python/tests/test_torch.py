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

    def test_a_module_larger_than_the_budget_is_refused(self):
        with self.assertRaises(ValueError):
            predictive_offloading.manage({"a": linear(0)}, vram_budget=1024)


if __name__ == "__main__":
    unittest.main()
