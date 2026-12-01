"""
The decoding probe, and the two things it must not get wrong.

`tools/profile/decoder_probe.py` is the instrument that found
`aten::nonzero` at 42.1% of the search. Its own numbers cannot be
asserted -- they are timings, and this project's record is full of
reasons to distrust one from an unlabelled machine. What can be asserted
is that it measures the shape the real graph has, and that its comparison
**refuses** a change that moved an answer, which is what makes it a gate
rather than a stopwatch.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PROBE = REPO_ROOT / "tools" / "profile" / "decoder_probe.py"


def test_the_probe_exists_where_the_entry_says_it_does():
    assert PROBE.is_file()


class TestItMeasuresTheShapeThatCosts:
    """
    **The property that makes the probe worth anything.** A graph whose
    hub states spread their arcs over every label produces no factoring
    groups, so no non-emitting arcs, so the closure never runs -- and the
    probe would measure half the search while looking correct. The first
    version did exactly that.
    """

    def test_the_generator_concentrates_a_hub_on_few_labels(self):
        source = PROBE.read_text()
        assert "hub_labels" in source, (
            "the generator does not restrict a hub's labels, so label "
            "factoring will find no groups and the closure will not run"
        )

    def test_it_pins_one_thread(self):
        """
        A timing taken with torch free to choose its thread count is not
        comparable between runs, and production pins one thread a shard.
        """
        assert "set_num_threads(1)" in PROBE.read_text()

    def test_it_records_a_fingerprint_and_not_only_a_time(self):
        source = PROBE.read_text()
        for field in ("best_cost", "words", "emitting", "non_emitting"):
            assert f'"{field}"' in source, (
                f"the probe does not record {field}, so a change that "
                f"moved an answer could be read as a speedup"
            )


class TestTheComparisonIsAGate:
    """
    Driven as a subprocess, because what is under test is the exit
    status: a comparison that reported a speedup and exited 0 while an
    answer had moved would be the most misleading thing in the
    repository.
    """

    def run(self, tmp_path, before, after):
        first = tmp_path / "before.json"
        second = tmp_path / "after.json"
        first.write_text(json.dumps(before))
        second.write_text(json.dumps(after))
        return subprocess.run(
            [
                sys.executable,
                str(PROBE),
                "--compare",
                str(first),
                str(second),
            ],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
        )

    @staticmethod
    def reading(ms, cost=12.5, words=(1, 2, 3)):
        return {
            "arcs": 10,
            "emitting": 6,
            "non_emitting": 4,
            "runs": [
                {
                    "sharpness": 0.6,
                    "ms": ms,
                    "frames": 100,
                    "ms_per_frame": ms / 100,
                    "emitting": 500,
                    "non_emitting": 200,
                    "rounds": 100,
                    "best_cost": cost,
                    "words": list(words),
                }
            ],
        }

    def test_an_identical_answer_passes(self, tmp_path):
        done = self.run(tmp_path, self.reading(200.0), self.reading(100.0))
        assert done.returncode == 0, done.stdout + done.stderr
        assert "2.000x" in done.stdout
        assert "bit-identical" in done.stdout

    def test_a_moved_cost_fails(self, tmp_path):
        done = self.run(tmp_path, self.reading(200.0), self.reading(100.0, cost=12.6))
        assert done.returncode == 1, (
            "the comparison reported a speedup and exited 0 although the "
            "best cost had moved"
        )
        assert "best_cost moved" in done.stdout

    def test_a_moved_word_sequence_fails(self, tmp_path):
        done = self.run(
            tmp_path, self.reading(200.0), self.reading(100.0, words=(1, 2, 4))
        )
        assert done.returncode == 1
        assert "words moved" in done.stdout

    @pytest.mark.parametrize("counter", ["emitting", "non_emitting", "frames"])
    def test_a_moved_counter_fails(self, tmp_path, counter):
        """
        The counters are the search's own account of what it evaluated, so
        a change that moved one changed the search even where the answer
        happened to survive.
        """
        after = self.reading(100.0)
        after["runs"][0][counter] += 1
        done = self.run(tmp_path, self.reading(200.0), after)
        assert done.returncode == 1
        assert f"{counter} moved" in done.stdout
