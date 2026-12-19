"""40-layer oracle on a 16-token synthetic prompt (12 prefill, 4 token by token).

Records the executed official model once (about 1 minute), then replays the C++ per layer ("forced") and end to
end ("free"). Longer contexts and the 512-entry retrieval limit are covered by the `long` recording, see REPORT.md.
"""
import argparse
import os
import unittest

import oracle
import warpgrid_src

NAME = "tiny"


def setUpModule():
    if not warpgrid_src.available():
        raise unittest.SkipTest(warpgrid_src.UNAVAILABLE)


def run(edit, free=False):
    a = argparse.Namespace(name=NAME, edit=edit)
    stale = oracle.rec(NAME, f"{edit or 'nat'}.free.logits")
    if os.path.exists(stale):
        os.remove(stale)
    oracle.native(a, free=free)
    return oracle.compare(a)


class Oracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(oracle.rec(NAME, "meta.json")):
            oracle.record(argparse.Namespace(name=NAME, prefill=12, total=16, seed=7, mode="native", interpret=False))

    def test_corrected_build_is_bit_exact(self):
        r = run("fix_all", free=True)
        for phase, t in r["total"].items():
            for k in ("attn_changed", "hidden_changed", "selection_differs", "routes_differ"):
                self.assertEqual(t[k], 0, (phase, k))
        self.assertEqual(r["free_run"]["max_abs"], 0)

    def test_pinned_commit_differs_only_by_rounding(self):
        r = run("")
        self.assertEqual(r["commit"], "98277090652b931bf9580f9f5c0b49dad8db7889")
        for phase, t in r["total"].items():
            self.assertEqual((t["selection_differs"], t["routes_differ"]), (0, 0), phase)
            self.assertGreater(t["attn_changed"], 0, phase)  # remove this line once the patches are merged
            self.assertLess(t["attn_changed"], .015 * t["attn_values"], phase)
            self.assertLess(t["hidden_max_rel"], .02, phase)

    def test_attention_scale_is_the_main_cause(self):
        for phase, t in run("fix_scale")["total"].items():
            self.assertEqual(t["attn_changed"], 0, phase)
            self.assertLess(t["hidden_changed"], 10, phase)

    def test_seeded_bugs_are_seen(self):
        # bug: phases in which a 16-token prompt must expose it
        want = {"bug_latent_pos": ("prefill", "ar"), "bug_window_yarn": ("prefill", "ar"), "bug_weight_bf16": ("prefill", "ar"),
                "bug_kv_group": ("prefill", "ar"), "bug_engram_sqrt": ("prefill", "ar"), "bug_swiglu_clamp": ("prefill", "ar"),
                "bug_ring_order": ("ar",), "bug_prefill_width": ("prefill",)}
        for bug, phases in want.items():
            with self.subTest(bug):
                t = run(bug)["total"]
                self.assertEqual(tuple(k for k, v in t.items() if v["hidden_changed"]), phases)


if __name__ == "__main__":
    unittest.main()
