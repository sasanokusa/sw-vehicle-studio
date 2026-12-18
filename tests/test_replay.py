import unittest
from types import SimpleNamespace

from swstudio.physics.replay import compare, schedule


class ReplayTests(unittest.TestCase):
    def test_irregular_ticks(self):
        rows = [{"a": "0"}, {"a": "3"}, {"a": "6"}]
        result = SimpleNamespace(x=[0., 2., 3., 8., 9.])
        metrics, points = compare(rows, [0, 3, 5], result, {"a": "x"})
        self.assertEqual(metrics["a"]["mae"], 1.5)
        self.assertEqual(metrics["a"]["worst_tick"], 5)
        self.assertEqual(points[0]["predicted"]["a"], 3.)

    def test_constant_signal(self):
        metrics, _ = compare([{}, {"a": "0"}], [0, 1], SimpleNamespace(x=[0.]), {"a":"x"})
        self.assertFalse(metrics["a"]["observed_varies"])

    def test_button_transitions(self):
        p = SimpleNamespace(part_id="run", def_id="button_toggle", props={"custom_name":"A"})
        rows = [{"btn:A":v} for v in "0011"]
        events, _ = schedule(rows, [0, 6, 30, 36], [p])
        self.assertEqual(events, [(0., "run", "toggled", False), (.5, "run", "toggled", True)])
        with self.assertRaises(ValueError):
            schedule(rows, [0, 6, 30, 36], [p,p])
