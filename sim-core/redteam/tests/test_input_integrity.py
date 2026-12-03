"""Audit M5: non-finite sensor values and unverified Remote ID claims. Run: python -m pytest -q redteam/tests"""
import os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from fusion import Fusion, Track                            # noqa: E402


def _det(p, md, cov=None):
    return {"pos": np.array(p, float), "cov": np.diag([9.0, 30.0, 100.0]) if cov is None else cov, "tid": 1, "md": md}


def _fly(path, md_fn, rid_fn=None, steps=160, poison=None):
    """Drive the hardened fusion for `steps` radar frames; returns (fusion, longest track)."""
    Track._next = 1
    f = Fusion({"hardened": True})
    for k in range(steps):
        t = k * 0.5
        p = path(t)
        f.predict()
        d = _det(p, md_fn(k))
        if poison and k in poison:
            d = poison[k](d)
        f.update_radar(t, [d])
        if k % 2 == 0:
            f.update_rf(t, [], rid_fn(k, p) if rid_fn else [])
            f.update_acoustic(t, [])
        f.evidence(t, k % 2 == 0)
    return f, max(f.all_tracks(), key=lambda x: len(x.hist))


def drone(t):
    start, end = np.array([600.0, 0.0, 40.0]), np.array([100.0, 0.0, 40.0])
    return start + (end - start) * min(t / 30.0, 1.0)


def bird(t):
    return np.array([-900.0 + 8.0 * t, 300.0, 60.0])


class NonFiniteInputs(unittest.TestCase):
    def test_nan_micro_doppler_does_not_poison_the_track(self):
        clean_f, clean = _fly(drone, lambda k: 2.9)
        f, tr = _fly(drone, lambda k: 2.9, poison={10: lambda d: {**d, "md": float("nan")}})
        self.assertTrue(np.isfinite(tr.p) and np.isfinite(tr.md))
        self.assertEqual(len(f.alerts), len(clean_f.alerts))
        self.assertGreaterEqual(len(f.alerts), 1)              # the drone still alerts
        self.assertTrue(any(a["sensor"] == "radar" and a["state"] == "fault" for a in f.sensor_alerts))
        self.assertFalse(any(a["state"] == "fault" for a in clean_f.sensor_alerts))

    def test_non_finite_plot_position_or_covariance_is_dropped(self):
        bad_pos = {20: lambda d: {**d, "pos": np.array([np.nan, 0.0, 40.0])},
                   21: lambda d: {**d, "cov": np.diag([np.inf, 1.0, 1.0])}}
        f, tr = _fly(drone, lambda k: 2.9, poison=bad_pos)
        self.assertTrue(all(np.all(np.isfinite(x.pos)) for x in f.all_tracks()))
        self.assertTrue(np.isfinite(tr.p))
        self.assertGreaterEqual(len(f.alerts), 1)

    def test_non_finite_evidence_part_raises_a_fault_not_a_nan_score(self):
        f, tr = _fly(drone, lambda k: 2.9, steps=20)
        tr.kin = float("nan")                                   # e.g. a future evidence source breaking
        f.evidence(20 * 0.5, False)
        self.assertTrue(np.isfinite(tr.p))
        self.assertTrue(any(a["sensor"] == "fusion" and a["state"] == "fault" for a in f.sensor_alerts))


class UnverifiedRemoteId(unittest.TestCase):
    @staticmethod
    def ghost(n_nodes):
        def rid(k, p):
            return [{"pos": p + np.array([3.0, 0, 0]), "op": np.array([900.0, -900.0, 1.5]), "serial": f"GHOST-{k}",
                     "src_az": [(0, 123.0)] * n_nodes, "tid": -2}]
        return rid

    def test_rid_heard_by_fewer_than_two_df_nodes_adds_nothing(self):
        _, base = _fly(bird, lambda k: None)
        for nodes in (0, 1):
            f, tr = _fly(bird, lambda k: None, rid_fn=self.ghost(nodes))
            self.assertEqual(tr.parts.get("remote_id"), 0.0)
            self.assertAlmostEqual(tr.p, base.p, places=6)       # a bird stays a bird (was 0.0148 -> 0.8587)
            self.assertEqual(f.alerts, [])
            self.assertFalse(tr.rid_ops)                        # no pilot dispatch from a claim

    def test_unverified_rid_does_not_move_the_track(self):
        def drag(k, p):
            return [{"pos": p + np.array([0.0, 39.0, 0.0]), "op": np.array([0.0, 0.0, 1.5]), "serial": "X", "src_az": [], "tid": -2}]
        _, tr = _fly(bird, lambda k: None, rid_fn=drag, steps=80)
        self.assertLess(np.linalg.norm(tr.pos[:2] - bird(79 * 0.5)[:2]), 15.0)


if __name__ == "__main__":
    unittest.main()
