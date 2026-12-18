# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==1.26.4"]
# ///
"""Test the current checkout without importing the simulator or training stack.
Run from the repository root with uv run --python 3.11 demo/public/flightmare/check_target.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SOURCE = Path("flightrl_v2")


def load_task():
    # Extract only the four Python modules used by the target task. Namespace
    # packages avoid importing the optional training and native simulator stack.
    with tempfile.TemporaryDirectory() as folder:
        for module in ('core/types', 'core/base_task', 'tasks/base', 'tasks/target_reaching'):
            rel = f'flightrl_v2/{module}.py'
            path = Path(folder, rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((SOURCE / rel).read_bytes())
        sys.path.insert(0, folder)
        try:
            from flightrl_v2.tasks.target_reaching import TargetReachingTask
            if not Path(sys.modules[TargetReachingTask.__module__].__file__).is_relative_to(folder):
                raise RuntimeError('Unexpected module source')
            return TargetReachingTask
        finally:
            sys.path.pop(0)


TargetTask = load_task()


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.task = TargetTask()

    def step(self, x=0., speed=0.):
        obs = np.zeros(12, dtype=np.float32)
        obs[0], obs[2], obs[6] = x, 5., speed
        info = {}
        reward, _ = self.task.compute_reward(obs, np.zeros(4, dtype=np.float32), obs, info)
        return reward, self.task.is_terminated(obs, info)

    def full_hold(self):
        for _ in range(49):
            self.assertFalse(self.step()[1])
        self.assertTrue(self.step()[1])

    def test_bonus_is_not_completion(self):
        self.assertEqual(self.step(), (100., False))
        self.assertEqual(self.step(), (0., False))

    def test_fifty_consecutive_steps(self):
        self.full_hold()

    def test_fast_pass(self):
        for _ in range(50):
            self.assertFalse(self.step(speed=1.)[1])

    def test_position_at_boundary_breaks_hold(self):
        for _ in range(49):
            self.step()
        self.assertFalse(self.step(x=.5)[1])
        self.full_hold()

    def test_speed_at_boundary_breaks_hold(self):
        for _ in range(49):
            self.step()
        self.assertFalse(self.step(speed=.5)[1])
        self.full_hold()

    def test_reset_clears_progress_and_restores_bonus(self):
        for _ in range(49):
            self.step()
        self.task.reset()
        self.assertEqual(self.step(), (100., False))


    def test_round_partial_step_up(self):
        self.task.config.success_hold_time = 0.051
        self.assertFalse(self.step()[1])
        self.assertFalse(self.step()[1])
        self.assertTrue(self.step()[1])

    def test_short_hold_still_requires_a_valid_sample(self):
        self.task.config.success_hold_time = 0.005
        self.assertFalse(self.step(x=2.)[1])
        self.assertTrue(self.step()[1])

    def test_exact_decimal_multiple(self):
        self.task.config.success_hold_time = 0.14
        for _ in range(6):
            self.assertFalse(self.step()[1])
        self.assertTrue(self.step()[1])

    def test_invalid_timing(self):
        for field, value in (("dt", 0), ("dt", float("nan")), ("success_hold_time", -1)):
            self.task = TargetTask()
            setattr(self.task.config, field, value)
            with self.assertRaises(ValueError):
                self.step()


if __name__ == '__main__':
    unittest.main(verbosity=2)
