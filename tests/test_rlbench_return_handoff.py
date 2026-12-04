import unittest

from rlbench_buttons.eval_return_handoff import handoff_ready


class ReturnHandoffTest(unittest.TestCase):
    def test_requires_exactly_one_correct_press_and_a_later_verified_return(self):
        self.assertTrue(handoff_ready([(50, 0)], 100, True, 0.004, 0))
        self.assertFalse(handoff_ready([], 100, True, 0.004, 0))
        self.assertFalse(handoff_ready([(50, 0)], 50, True, 0.004, 0))
        self.assertFalse(handoff_ready([(50, 0)], 100, False, 0.004, 0))
        self.assertFalse(handoff_ready([(50, 0)], 100, True, 0.006, 0))
        self.assertFalse(handoff_ready([(50, 1)], 100, True, 0.004, 0))
        self.assertFalse(handoff_ready([(50, 0), (90, 1)], 100, True, 0.004, 0))
