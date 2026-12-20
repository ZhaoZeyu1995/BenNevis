"""
A swept weight's figure goes beside the reading, never into it.

**The arrangement is the oracle lane's and is taken for the same
reason.** A sweep's first weight is the decode's own reading --
`hyp.wrd.trn` and `results.wrd.txt`, the two files the WER gate reads --
and every other weight is a second measurement of the same lattices.
Putting a weight in the *directory* name instead, `_rs0.9` and the rest,
would hand `decode_outputs` several directories and it takes whichever
sorts last; and a full stop in a directory name is admitted by stage
10's `_rs[^_]+` vocabulary while reading as a version number. So the
weight rides the file name, which no gate globs: the nightly's summary
table matches `results.wrd.txt` exactly and the artefact collection
matches `results.wrd*.txt`, so a mixture is collected and never
tabulated as a reading.

**Lifted out of `main` for the reason `write_oracle` was**, and tested
for the same reason: nothing in tiers 1, 1b or 2 reaches an entry
point's `main`, and this composes an ordering, a name and a score where
getting any of them wrong is quiet rather than loud -- hypotheses out of
the scp's order change nothing that is scored and every byte of the
file, and a figure written to the wrong name is a measurement lost.

Tier 1: `BenNevis.utils.scoring` is standard library and
`BenNevis.decode.pipeline` resolves its k2-dependent submodules lazily.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from BenNevis.run.decode_k2 import write_mixture

#: `u2` comes first in what the sweep returned and second in the scp, so
#: the output order is a real question rather than an accident -- the
#: same fixture shape the oracle's tests use, for the same reason.
CHOSEN = [("u2", ["A", "B"]), ("u1", ["C", "D"])]
ENTRIES = [("u1", "ark:1"), ("u2", "ark:2")]
UTT2SPK = {"u1": "spk1", "u2": "spk2"}
REFERENCE = {"spk1-u1": ["C", "D"], "spk2-u2": ["A", "B"]}
COUNTERS = {"utterances": 2, "rescored": 2, "changed": 1, "unscorable": 0}


def write(weight, chosen=None, output=None, reference=None):
    return write_mixture(
        weight,
        CHOSEN if chosen is None else chosen,
        COUNTERS,
        REFERENCE if reference is None else reference,
        ENTRIES,
        UTT2SPK,
        output,
    )


class TestTheNamesTheGateDoesNotRead:
    def test_it_writes_its_own_pair(self, tmp_path):
        write(0.9, output=tmp_path)
        assert (tmp_path / "hyp.wrd.mix0.9.trn").is_file()
        assert (tmp_path / "results.wrd.mix0.9.txt").is_file()

    def test_it_leaves_the_reading_alone(self, tmp_path):
        """
        The property the whole arrangement is for: a sweep must not move
        the figure the ledger gates, whatever it reports beside it.
        """
        (tmp_path / "hyp.wrd.trn").write_text("X (spk1-u1)\n", encoding="utf-8")
        (tmp_path / "results.wrd.txt").write_text("WER 1.00%\n", encoding="utf-8")
        write(0.9, output=tmp_path)
        assert (tmp_path / "hyp.wrd.trn").read_text(encoding="utf-8") == (
            "X (spk1-u1)\n"
        )
        assert (tmp_path / "results.wrd.txt").read_text(encoding="utf-8") == (
            "WER 1.00%\n"
        )

    def test_the_weight_is_formatted_without_trailing_zeros(self, tmp_path):
        """
        `%g`, so an end reads `mix1` and `mix0` rather than `mix1.000000`
        -- and two weights can never collide in one name, which is what
        the sweep's own refusal of a repeat guarantees upstream.
        """
        write(1.0, output=tmp_path)
        write(0.0, output=tmp_path)
        assert (tmp_path / "results.wrd.mix1.txt").is_file()
        assert (tmp_path / "results.wrd.mix0.txt").is_file()

    def test_the_names_are_outside_the_summary_glob(self, tmp_path):
        """
        Asserted against the glob itself rather than by eye: the
        nightly tabulates `results.wrd.txt` and collects
        `results.wrd*.txt`, so a mixture must match the second and not
        the first.
        """
        import fnmatch

        write(0.9, output=tmp_path)
        name = "results.wrd.mix0.9.txt"
        assert not fnmatch.fnmatch(name, "results.wrd.txt")
        assert fnmatch.fnmatch(name, "results.wrd*.txt")


class TestTheOrderIsTheScpsOrder:
    def test_the_hypotheses_are_written_in_the_scp_order(self, tmp_path):
        """
        Which changes nothing that is scored -- `score` looks every
        utterance up by id -- and every byte of the file. Keeping it
        independent of how the sweep returned them is what makes the
        file diffable against the reading beside it.
        """
        write(0.9, output=tmp_path)
        assert (tmp_path / "hyp.wrd.mix0.9.trn").read_text(encoding="utf-8") == (
            "C D (spk1-u1)\nA B (spk2-u2)\n"
        )

    def test_the_key_is_the_speaker_and_the_utterance(self, tmp_path):
        """
        The oracle lane's own defect, which would be quiet here too: a
        raw utterance id writes a file `score` cannot match against the
        reference, and the figure would be every word deleted.
        """
        line = write(0.9, output=tmp_path)
        assert "0.00%" in line, line


class TestTheFigureIsReadBackOffTheFile:
    def test_it_scores_what_it_wrote(self, tmp_path):
        """
        Rather than scoring the chosen hypotheses directly, so that a
        `.trn` written wrongly shows up in the figure rather than only
        in a file nobody reads.
        """
        line = write(
            0.9, chosen=[("u1", ["C", "Q"]), ("u2", ["A", "B"])], output=tmp_path
        )
        assert "WER at interpolation weight 0.9 25.00%" in line, line
        assert (tmp_path / "results.wrd.mix0.9.txt").read_text(
            encoding="utf-8"
        ) == line + "\n"

    def test_the_label_names_the_weight(self, tmp_path):
        """
        A sweep writes several of these and they are compared by eye;
        a label that did not say which weight is which would make the
        files indistinguishable once copied out of their names.
        """
        assert write(0.0, output=tmp_path).startswith("WER at interpolation weight 0")

    def test_the_label_is_not_the_readings(self, tmp_path):
        """
        **And it must not be the bare `WER `, which is what the Kaggle
        lane's parser anchors on.** `read_results` searches
        `^WER\\s+([\\d.]+)%` -- anchored for exactly this reason when the
        oracle's label arrived -- so a mixture labelled `WER` would be
        parsed as the run's own reading by whichever file was read last.
        """
        import re

        line = write(0.9, output=tmp_path)
        assert not re.match(r"^WER\s+[\d.]+%", line), line
