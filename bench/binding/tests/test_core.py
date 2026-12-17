"""The binding: units are loaded and unloaded by Python callables on the library's threads, a use waits for its unit
with the interpreter free for them, and the budget is never passed."""
import json, threading, time, unittest
import predictive_offloading_core as oc

MB = 1 << 20


class Fake:
    def __init__(self, load_s):
        self.load_s, self.loads, self.unloads, self.now, self.peak = load_s, [], [], 0, 0
        self.lock = threading.Lock()

    def load(self, unit):
        time.sleep(self.load_s)
        with self.lock:
            self.loads.append(unit)
            self.now += 1
            self.peak = max(self.peak, self.now)

    def unload(self, unit):
        with self.lock:
            self.unloads.append(unit)
            self.now -= 1


def start(fake, units, budget, **kw):
    return oc.Offload([(100 * MB, 0)] * units, [budget * MB], fake.load, fake.unload, default_load_s=fake.load_s, **kw)


class Core(unittest.TestCase):
    def test_a_use_loads_its_unit_once_and_holds_it(self):
        fake = Fake(0.05)
        off = start(fake, 2, 1000)
        n = off.notifier()
        with n.wait(0, 0):
            self.assertTrue(off.resident(0))
        with n.wait(0, 1):
            pass
        self.assertEqual(fake.loads, [0])
        off.close()

    def test_what_the_computation_takes_is_out_of_the_budget(self):
        """2026-12-17: «бюджет это с активациями вместе»: 250 MB hold two units of 100 MB until the computation is
        told to take 100 MB of them."""
        fake = Fake(0.02)
        off = start(fake, 2, 250)
        n = off.notifier()
        for batch, unit in enumerate([0, 1, 0, 1]):
            with n.wait(unit, batch):
                pass
        self.assertEqual(fake.peak, 2)
        off.other(0, 100 * MB)
        fake.peak = 0
        for batch, unit in enumerate([0, 1, 0, 1], 4):
            with n.wait(unit, batch):
                pass
            time.sleep(0.1)
        self.assertEqual(fake.peak, 1, "never both again: 100 MB of weights and 100 MB of the computation in 250 MB")
        off.close()

    def test_a_short_budget_sends_the_other_unit_away(self):
        fake = Fake(0.02)
        off = start(fake, 2, 150)
        n = off.notifier()
        for batch, unit in enumerate([0, 1, 0, 1]):
            with n.wait(unit, batch):
                pass
        self.assertEqual(fake.peak, 1, "two units of 100 MB in a budget of 150 MB")
        self.assertGreaterEqual(len(fake.unloads), 3)
        off.close()

    def test_a_prefetch_hides_the_load_from_the_use(self):
        fake = Fake(0.2)
        off = start(fake, 1, 1000)
        n = off.notifier()
        n.prefetch(0)
        time.sleep(0.4)
        t = time.perf_counter()
        with n.wait(0, 0):
            waited = time.perf_counter() - t
        self.assertLess(waited, 0.05)
        used = [f for f in off.facts() if f["kind"] == "used"]
        self.assertTrue(used[0]["ready"])
        off.close()

    def test_a_failed_load_is_the_error_of_the_use(self):
        def broken(unit):
            raise OSError("broken file")
        off = oc.Offload([(MB, 0)], [10 * MB], broken, lambda u: None)
        with self.assertRaises(RuntimeError) as e:
            off.notifier().wait(0, 0)
        self.assertIn("broken file", str(e.exception))
        off.close()

    def test_a_run_ends_with_its_history_and_the_next_begins_with_it(self):
        fake = Fake(0.05)
        off = start(fake, 1, 1000)
        with off.notifier().wait(0, 0):
            pass
        history = off.close()
        loads = json.loads(history)["units"][0]["loads"]
        self.assertEqual(len(loads), 1)
        self.assertGreaterEqual(loads[0], 0.05)
        again = start(fake, 1, 1000, history=history)
        self.assertEqual(json.loads(again.close()), json.loads(history))
        with self.assertRaises(ValueError):
            start(fake, 2, 1000, history=history)


if __name__ == "__main__":
    unittest.main()
