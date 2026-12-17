"""The run-on guard for XTTS lines (server/runaway.py), on synthetic audio. numpy only.

    python3 -m unittest discover -s tests          (from the repo root)
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "server")
sys.path.insert(0, SERVER if os.path.isdir(SERVER) else "/app")

import runaway  # noqa: E402

SR = 24000


def tone(seconds, level=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def quiet(seconds, level=0.0):
    rng = np.random.default_rng(1)
    return (level * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def seconds(x):
    return len(x) / SR


class Lengths(unittest.TestCase):
    def test_limits_grow_with_the_text_and_slower_speech(self):
        self.assertLess(runaway.max_seconds("Okay."), 2.5)
        self.assertGreater(runaway.max_seconds("I'm doing okay, thanks for asking!"), 5.0)
        self.assertAlmostEqual(runaway.max_seconds("  Okay.  "), runaway.max_seconds("Okay."))
        self.assertGreater(runaway.max_seconds("Yes, please.", speed=0.5), runaway.max_seconds("Yes, please."))
        self.assertLess(runaway.expected_seconds("Yes, please."), runaway.max_seconds("Yes, please."))


class TrimTail(unittest.TestCase):
    def test_silence_and_breath_after_the_speech_go(self):
        x = np.concatenate([quiet(0.2), tone(1.0), quiet(3.0, level=0.002)])     # -45 dB below the tone
        y = runaway.trim_tail(x, SR)
        self.assertAlmostEqual(seconds(y), 1.2 + runaway.TAIL_KEEP, delta=0.05)
        np.testing.assert_array_equal(y, x[:len(y)])

    def test_a_click_after_the_speech_is_not_speech(self):
        x = np.concatenate([tone(1.0), quiet(1.0), tone(0.02), quiet(1.0)])
        self.assertAlmostEqual(seconds(runaway.trim_tail(x, SR)), 1.0 + runaway.TAIL_KEEP, delta=0.05)

    def test_silent_or_empty_audio_is_left_alone(self):
        self.assertEqual(len(runaway.trim_tail(quiet(1.0), SR)), SR)
        self.assertEqual(len(runaway.trim_tail(np.zeros(0, dtype=np.float32), SR)), 0)


class Guard(unittest.TestCase):
    def takes(self, *clips):
        made = []

        def make():
            made.append(1)
            return clips[min(len(made), len(clips)) - 1]
        return make, made

    def test_a_plausible_take_is_used_as_it_is(self):
        make, made = self.takes(np.concatenate([tone(0.8), quiet(2.0)]))
        y, takes, cut = runaway.guard(make, "Come here.", SR)
        self.assertEqual((len(made), takes, cut), (1, 1, False))
        self.assertAlmostEqual(seconds(y), 0.8 + runaway.TAIL_KEEP, delta=0.05)

    def test_a_take_that_runs_on_is_made_again(self):
        ran_on = np.concatenate([tone(0.6), quiet(0.3), tone(4.0)])
        make, made = self.takes(ran_on, np.concatenate([tone(0.7), quiet(1.0)]))
        y, takes, cut = runaway.guard(make, "Really?", SR)
        self.assertEqual((len(made), takes, cut), (2, 2, False))
        self.assertAlmostEqual(seconds(y), 0.7 + runaway.TAIL_KEEP, delta=0.05)

    def test_when_every_take_runs_on_the_shortest_is_cut_at_its_first_pause(self):
        long = np.concatenate([tone(0.6), quiet(0.3), tone(5.0)])
        shorter = np.concatenate([tone(0.6), quiet(0.3), tone(3.0)])
        make, made = self.takes(long, shorter, long)
        y, takes, cut = runaway.guard(make, "Okay.", SR, attempts=3)
        self.assertEqual((len(made), takes, cut), (3, 3, True))
        self.assertAlmostEqual(seconds(y), 0.6 + 0.1, delta=0.05)      # the pause, plus 0.1 s of it
        self.assertLess(abs(float(y[-1])), 1e-3)                        # faded out

    def test_a_pause_before_the_expected_end_is_not_the_cut(self):
        # "Mm, I missed you." pauses after "Mm"; the cut waits for a pause after the expected end.
        x = np.concatenate([tone(0.3), quiet(0.3), tone(1.0), quiet(0.4), tone(5.0)])
        y = runaway.cut_at_pause(x, SR, runaway.expected_seconds("Mm, I missed you."), runaway.max_seconds("Mm, I missed you."))
        self.assertAlmostEqual(seconds(y), 1.6 + 0.1, delta=0.05)

    def test_no_pause_at_all_cuts_at_the_limit(self):
        x = tone(8.0)
        limit = runaway.max_seconds("Okay.")
        y = runaway.cut_at_pause(x, SR, runaway.expected_seconds("Okay."), limit)
        self.assertAlmostEqual(seconds(y), limit, delta=0.03)

    def test_slow_speech_is_not_mistaken_for_running_on(self):
        text = "Oh, hi there! What are you doing here?"
        make, made = self.takes(tone(runaway.max_seconds(text, speed=0.6) - 0.5))
        _, takes, cut = runaway.guard(make, text, SR, speed=0.6)
        self.assertEqual((takes, cut), (1, False))


if __name__ == "__main__":
    unittest.main()
