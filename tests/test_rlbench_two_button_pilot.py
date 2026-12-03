import unittest

from rlbench_buttons.collect_two_button_pilot import validate_press_sequence


class TwoButtonPilotTest(unittest.TestCase):
    def test_maps_press_and_home_to_the_first_observation_at_or_after_each_event(self):
        self.assertEqual(
            validate_press_sequence(
                (0, 2), [(23, 0), (59, 2)], {1: 38}, list(range(0, 61, 2))
            ),
            (12, 19, 30),
        )

    def test_rejects_wrong_or_simultaneous_or_extra_presses(self):
        for events in (
            [(23, 0), (59, 1)],
            [(23, 0), (23, 2)],
            [(23, 0), (59, 2), (60, 1)],
        ):
            with self.subTest(events=events), self.assertRaisesRegex(ValueError, "presses"):
                validate_press_sequence((0, 2), events, {1: 38}, list(range(0, 61, 2)))

    def test_rejects_absent_or_late_home_and_second_press_before_final_action(self):
        ticks = list(range(0, 61, 2))
        for home in ({}, {1: 22}, {1: 59}):
            with self.subTest(home=home), self.assertRaisesRegex(ValueError, "home"):
                validate_press_sequence((0, 2), [(23, 0), (59, 2)], home, ticks)
        with self.assertRaisesRegex(ValueError, "terminal"):
            validate_press_sequence((0, 2), [(23, 0), (57, 2)], {1: 38}, ticks)

    def test_two_returns_require_a_distinct_final_return_at_episode_end(self):
        ticks = list(range(0, 81, 2))
        events = [(23, 0), (59, 2)]
        self.assertEqual(validate_press_sequence((0, 2), events, {1: 38, 2: 80}, ticks, final_return=True),
                         (12, 19, 30))
        for homes in ({1: 38}, {1: 38, 2: 59}, {1: 38, 2: 78}):
            with self.subTest(homes=homes), self.assertRaisesRegex(ValueError, "final return"):
                validate_press_sequence((0, 2), events, homes, ticks, final_return=True)
