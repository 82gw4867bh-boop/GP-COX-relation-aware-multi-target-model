"""Small synthetic examples of the shared matrix decisions."""

import json
from pathlib import Path
import unittest

from early_transfer import boundary_phase_c_seeds, phase_a_candidates, phase_c_shortlist
from end_only import Candidate, FoldEvidence, Structure, retain_transfers, shortlist


CONFIG = json.loads(Path(__file__).with_name("settings.json").read_text(encoding="utf8"))
DEATH, INSTITUTION, ICU, HOME = CONFIG["matrices"]["endpoint_order"]


def tree(call, expr="x0"):
    return dict(expression=expr, source_feature_names=["a", "b"], checkpoint_call_index=call)


def rule(pair, sources):
    return dict(interaction_pair=pair, expr=" AND ".join(pair), source_endpoints=sources)


class TransferTests(unittest.TestCase):
    def test_raw_gate_precedes_power(self):
        # The 0.4 link passes Boundary. Raising it to the Live-online power
        # before screening would incorrectly admit it at 0.5.
        pools = {HOME: [tree(1)]}
        features = {1: ["b", "a"], 2: ["a"]}
        selected = phase_a_candidates(ICU, pools, features, "boundary", CONFIG)
        self.assertEqual(selected[1][0]["mapped_expression"], "x1")
        self.assertAlmostEqual(selected[1][0]["transfer_weight"],
                               0.4 ** CONFIG["boundary"]["phase_a_weight_power"])
        self.assertEqual(selected[2], [])
        self.assertEqual(phase_a_candidates(ICU, pools, features, "live_online", CONFIG),
                         {1: [], 2: []})

    def test_call_limits(self):
        features = {i: ["a", "b"] for i in range(1, 6)}
        pools = {ICU: [tree(i, f"add(x0, {j})") for i in features for j in range(8)]}
        selected = phase_a_candidates(DEATH, pools, features, "boundary", CONFIG)
        self.assertEqual([len(items) for items in selected.values()], [4, 3, 3, 3, 3])
        selected = phase_a_candidates(DEATH, pools, features, "live_online", CONFIG)
        self.assertTrue(all(len(rows) == 2 for rows in selected.values()))
        self.assertEqual(selected[2][0]["recipient_checkpoint_call"], 2)
        self.assertEqual(selected[2][0]["checkpoint_call_index"], 1)

    def test_powered_gate_and_full_pool_recurrence(self):
        rules = [rule(["a", "b"], [DEATH, INSTITUTION, HOME]), rule(["c", "d"], [ICU])]
        kept = phase_c_shortlist(DEATH, rules, "live_online", CONFIG)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["source_endpoints"], [INSTITUTION, HOME])
        self.assertEqual(kept[0]["source_count"], 3)
        p = CONFIG["live_online"]["phase_c_weight_power"]
        self.assertAlmostEqual(kept[0]["mean_transfer_weight"], (0.4 ** p + 0.9 ** p) / 2)
        self.assertEqual(len(phase_c_shortlist(DEATH, rules, "boundary", CONFIG)), 2)
        self.assertEqual(len(boundary_phase_c_seeds([dict(interaction_pair=["b", "a"])],
                                                    kept, CONFIG)), 1)

    def test_end_only_order_and_gates(self):
        expr = Structure(ICU, "phaseA_gp", "f(a)", ("a",))
        indicator = Structure(ICU, "phaseC_main_effect", "a", ("a",), ("a",))
        chosen = shortlist(DEATH, [expr, indicator], ["a"], set(), CONFIG["matrices"],
                           CONFIG["end_only"])
        self.assertEqual(chosen, [Candidate(DEATH, expr, 0.8)])
        reference = (0.6,) * 4
        evidence = [FoldEvidence(chosen[0], reference, (0.61, 0.61, 0.58, 0.58), True),
                    FoldEvidence(Candidate(HOME, indicator, 0.8), reference,
                                 (0.7, 0.7, 0.7, 0.6), True)]
        self.assertEqual([c for c, _ in retain_transfers(evidence, CONFIG["end_only"])], chosen)

    def test_end_only_stable_ties(self):
        items = [Structure(src, "phaseC_main_effect", name, (name,), (name,))
                 for src, name in [(ICU, "b"), (INSTITUTION, "a")]]
        chosen = shortlist(HOME, items, ["a", "b"], set(), CONFIG["matrices"], CONFIG["end_only"])
        self.assertEqual(chosen, [Candidate(HOME, items[0], 0.8)])
