"""
Which rescoring flags `run/decode_k2.py` accepts.

**Lifted out of `main` so this can be asserted at all.** The checks
happen before a language directory is read or a graph built, which is
right -- the failure to avoid is a run that decodes for twenty minutes
and then reports a rescoring it could not do -- but it also meant they
could only ever have been exercised by a decode. `rescoring_complaint`
is a pure function over the parsed arguments, so tier 1 can ask it
everything.

**What it must get right is that every check is shared.** A neural model
and an n-gram price the same sequences: both need the graph's own
grammar subtracted, a list to re-rank and a lattice to draw it from. A
check that reached one kind of scorer and not the other would be this
project's most-repeated defect arriving in a new place -- `--lm`
reaching one invocation of two, `--compress` on the wrong binary,
`--position-dependent-phones` dropped in the middle.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import argparse

import pytest

from BenNevis.run.decode_k2 import rescoring_complaint

#: Arguments a rescoring run would be given, all coherent.
COHERENT = dict(
    rescore_arpa=None,
    rescore_lm=None,
    oracle=False,
    interpolate=None,
    # Present because `rescoring_complaint` reads it, which is the same
    # rule the dispatch tests' `set -u` environments follow: a flag the
    # code consults and the fixture omits makes every check here an
    # AttributeError rather than an assertion.
    interpolate_level="sentence",
    arpa="data/local/lm/lm_tgmed.arpa.gz",
    nbest=20,
    lattice_beam=8.0,
    search="viterbi",
)


def args(**overrides) -> argparse.Namespace:
    """The coherent arguments with `overrides` applied."""
    settings = dict(COHERENT)
    settings.update(overrides)
    return argparse.Namespace(**settings)


class TestWhenNothingIsAsked:
    def test_a_plain_decode_is_accepted(self):
        assert rescoring_complaint(args()) is None

    def test_and_its_other_flags_are_not_inspected(self):
        """
        A decode that is not rescoring may legitimately have no `--arpa`,
        no lattice and `--nbest 0`: those are rescoring's requirements,
        not the decoder's.
        """
        assert (
            rescoring_complaint(
                args(arpa=None, nbest=0, lattice_beam=None, search="k2")
            )
            is None
        )


class TestTheTwoModelsAreAlternatives:
    def test_both_at_once_is_refused(self):
        """
        `NbestRescorer` replaces the graph's grammar contribution with
        the new model's, once. Two models would subtract one contribution
        and add two, which is not any model's score of anything;
        interpolating them would be a third kind of scorer.
        """
        complaint = rescoring_complaint(
            args(rescore_arpa="big.arpa", rescore_lm="lm.pt")
        )
        assert complaint is not None
        assert "alternatives" in complaint

    def test_either_alone_is_accepted(self):
        assert rescoring_complaint(args(rescore_arpa="big.arpa")) is None
        assert rescoring_complaint(args(rescore_lm="lm.pt")) is None


@pytest.mark.parametrize("flag", ["rescore_arpa", "rescore_lm"])
class TestEveryCheckReachesBothKinds:
    """
    **Parametrised over the two scorers deliberately.** The defect to
    prevent is a check that applies to one and not the other, so each is
    asked the same four questions rather than the n-gram being tested and
    the neural model assumed to behave.
    """

    def test_it_needs_the_graphs_own_grammar(self, flag):
        complaint = rescoring_complaint(args(**{flag: "m", "arpa": None}))
        assert complaint is not None and "--arpa" in complaint

    def test_it_needs_a_list_to_re_rank(self, flag):
        complaint = rescoring_complaint(args(**{flag: "m", "nbest": 1}))
        assert complaint is not None and "--nbest" in complaint

    def test_it_needs_a_lattice_to_draw_the_list_from(self, flag):
        complaint = rescoring_complaint(args(**{flag: "m", "lattice_beam": None}))
        assert complaint is not None and "--lattice-beam" in complaint

    def test_it_needs_the_search_that_keeps_one(self, flag):
        complaint = rescoring_complaint(args(**{flag: "m", "search": "k2"}))
        assert complaint is not None and "viterbi" in complaint

    def test_the_message_names_the_flag_that_was_given(self, flag):
        """
        Not the other one. A run told "--rescore-arpa needs --nbest" when
        it passed `--rescore-lm` sends its reader to the wrong place.
        """
        complaint = rescoring_complaint(args(**{flag: "m", "nbest": 1}))
        given = "--" + flag.replace("_", "-")
        other = "--rescore-lm" if flag == "rescore_arpa" else "--rescore-arpa"
        assert given in complaint
        assert other not in complaint


class TestTheOracleWantsTheSameList:
    """
    `--oracle` consumes the n-best list exactly as a rescorer does, so it
    shares the list's preconditions -- and shares them *here*, because a
    check that reached one consumer and not another is this project's
    most-repeated defect in a new place.
    """

    def test_it_is_accepted_on_its_own(self):
        assert rescoring_complaint(args(oracle=True)) is None

    def test_it_is_accepted_beside_a_rescorer(self):
        assert rescoring_complaint(args(oracle=True, rescore_lm="lm.pt")) is None

    def test_it_needs_a_list(self):
        complaint = rescoring_complaint(args(oracle=True, nbest=1))
        assert complaint is not None and "--oracle" in complaint

    def test_it_needs_a_lattice(self):
        complaint = rescoring_complaint(args(oracle=True, lattice_beam=None))
        assert complaint is not None and "--oracle" in complaint

    def test_it_needs_the_search_that_keeps_one(self):
        complaint = rescoring_complaint(args(oracle=True, search="k2"))
        assert complaint is not None and "--oracle" in complaint

    def test_it_does_not_need_the_old_grammar(self):
        """
        The one precondition it does **not** share, and the asymmetry is
        the point. Rescoring subtracts the contribution the decoding
        graph charged and so cannot proceed without `--arpa`; the oracle
        compares words with words and opens no model at all, so requiring
        it would demand a download for a measurement that never reads it.
        """
        assert rescoring_complaint(args(oracle=True, arpa=None)) is None
        # And still required of a rescorer, so the exemption is narrow
        # rather than a hole: a test that only permits something passes
        # once the thing it guards has been deleted.
        complaint = rescoring_complaint(args(rescore_lm="lm.pt", arpa=None))
        assert complaint is not None and "--arpa" in complaint


class TestTheTwoReadingsShareOneFormatter:
    """
    `report` writes both the decode's reading and the oracle's bound, and
    the two are compared with each other by eye and by diff -- so a
    second copy of the format string is how they come to differ in a
    decimal place and make that comparison unreadable. This project has
    paid four times for a value living in two places.

    The first assertion is the load-bearing one: the ordinary line's
    bytes are what the recipe's WER gate and the Kaggle kernel both
    parse, and this change must not have moved a character of them.
    """

    def counts(self):
        from BenNevis.utils.scoring import Counts

        return Counts(
            substitutions=3942,
            deletions=1402,
            insertions=355,
            reference_words=20138,
            sentences=1089,
            sentence_errors=1000,
        )

    def test_the_readings_line_is_byte_for_byte_what_it_always_was(self, tmp_path):
        from BenNevis.run.decode_k2 import report

        path = tmp_path / "results.wrd.txt"
        report(self.counts(), path, "WER")
        assert path.read_text(encoding="utf-8") == (
            "WER 28.30%  [5699/20138 words, 3942 sub, 1402 del, 355 ins]\n"
        )

    def test_the_oracle_differs_only_in_its_label(self, tmp_path):
        from BenNevis.run.decode_k2 import report

        reading = report(self.counts(), tmp_path / "a.txt", "WER")
        bound = report(self.counts(), tmp_path / "b.txt", "oracle WER")
        assert bound == "oracle " + reading

    def test_it_creates_the_directory_it_writes_into(self, tmp_path):
        from BenNevis.run.decode_k2 import report

        path = tmp_path / "aw_1.0" / "results.wrd.oracle.txt"
        report(self.counts(), path, "oracle WER")
        assert path.is_file()


class TestInterpolationTurnsTwoModelsIntoOne:
    """
    The refusal next door is now conditional, and these pin both sides of
    it: the pair is still refused on its own, and `--interpolate` is what
    makes it coherent rather than a flag that quietly permits two models
    applied twice.
    """

    def both(self, **overrides):
        settings = dict(rescore_arpa="big.arpa", rescore_lm="lm.pt")
        settings.update(overrides)
        return args(**settings)

    def test_the_pair_alone_is_still_refused(self):
        complaint = rescoring_complaint(self.both())
        assert complaint is not None
        assert "alternatives" in complaint

    def test_the_refusal_names_the_flag_that_fixes_it(self):
        """
        It used to say interpolating "would be a third kind of scorer",
        which is true and told the reader nothing to do. That scorer
        exists, so the message names it -- a refusal that describes an
        unbuilt thing is a stale comment with a worse blast radius.
        """
        complaint = rescoring_complaint(self.both())
        assert "--interpolate" in complaint

    def test_the_pair_with_a_weight_is_accepted(self):
        assert rescoring_complaint(self.both(interpolate=0.5)) is None

    @pytest.mark.parametrize("weight", [0.0, 1.0])
    def test_the_ends_are_accepted_too(self, weight):
        """
        They are exactly the single-model lanes, which is what makes a
        sweep a superset of both existing readings; refusing them would
        make the sweep's endpoints a different configuration from the
        readings they are meant to reproduce.
        """
        assert rescoring_complaint(self.both(interpolate=weight)) is None

    @pytest.mark.parametrize("weight", [-0.1, 1.1, 2.0])
    def test_a_weight_outside_zero_to_one_is_refused(self, weight):
        complaint = rescoring_complaint(self.both(interpolate=weight))
        assert complaint is not None and "[0, 1]" in complaint

    @pytest.mark.parametrize("single", ["rescore_arpa", "rescore_lm"])
    def test_it_needs_both_models(self, single):
        """
        **Wrong rather than broken, which is why it is refused.** A
        weight with one model would silently scale nothing -- the class
        short-circuits to that model at either end and mixes it with an
        absent one in between -- and the reading would look like a tuned
        rescoring.
        """
        settings = {"rescore_arpa": None, "rescore_lm": None, single: "m"}
        complaint = rescoring_complaint(args(interpolate=0.5, **settings))
        assert complaint is not None and "--interpolate" in complaint

    def test_it_still_needs_the_list_and_the_lattice(self):
        for broken in (dict(nbest=1), dict(lattice_beam=None), dict(search="k2")):
            assert rescoring_complaint(self.both(interpolate=0.5, **broken)) is not None


class TestMainSweepsTheInterpolationWeights:
    """
    **The test the flag tests cannot be.** `rescoring_complaint` can
    accept `--interpolate` perfectly while `main` builds an `ArpaScorer`
    and ignores it -- a reading that looks like an interpolated one and
    is the n-gram lane, which is the fifth time this project would have
    had a complete, tested replacement that nothing called.

    **It pinned `InterpolatedScorer`'s construction until the sweep took
    it over**, and that is a retirement by structure rather than by
    inconvenience: `main` now hands the weights and the two models to
    `interpolation_sweep`, which builds one mixture per weight -- so the
    construction is `tests/decode/test_interpolated_scorer.py`'s to
    assert and the *wiring* is still this class's. What a sweep adds is
    a second way to be silently wrong, the models the wrong way round,
    which inverts every weight it reports while failing nothing.

    Parsed rather than searched as text, so reformatting cannot break it,
    and the import is asserted beside the call because `main` imports its
    scorers locally to keep the module cheap.
    """

    def main_tree(self):
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[2] / "BenNevis" / "run" / "decode_k2.py"
        )
        module = ast.parse(source.read_text(encoding="utf-8"))
        return next(
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )

    def sweep_tuple(self):
        """
        The `sweep = (weights, neural, ngram)` assignment.

        A tuple rather than three variables because the three travel
        together or the lane is incoherent, and because that makes this
        assertion one node to find.
        """
        import ast

        return next(
            node.value
            for node in ast.walk(self.main_tree())
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "sweep"
                for target in node.targets
            )
            and isinstance(node.value, ast.Tuple)
        )

    def test_it_calls_the_sweep(self):
        import ast

        called = {
            node.func.id
            for node in ast.walk(self.main_tree())
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "interpolation_sweep" in called, (
            "main accepts --interpolate and never sweeps, so the flag is "
            "honoured by the argument check alone"
        )

    def test_the_parsed_weights_reach_it(self):
        """
        The *parsed* weights, not the raw string: `interpolation_sweep`
        iterates what it is given, so a string would be swept one
        character at a time and `"0.9"` would become four weights, three
        of which are not numbers.
        """
        import ast

        elements = [ast.unparse(node) for node in self.sweep_tuple().elts]
        assert elements[0] == "interpolation_weights(args.interpolate)", elements

    def test_the_models_are_the_right_way_round(self):
        """
        **The sweep's own way of being wrong rather than broken.**
        Swapping the two makes every weight report its complement, so a
        sweep would be a mirror of itself and nothing would fail: the
        ends would still reproduce two readings on record, just the
        wrong one each.
        """
        import ast

        elements = [ast.unparse(node) for node in self.sweep_tuple().elts]
        assert elements[1] == "neural", elements
        assert "ArpaScorer" in elements[2], elements
        call = next(
            node
            for node in ast.walk(self.main_tree())
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "interpolation_sweep"
        )
        passed = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
        assert passed.get("neural") == "neural_scorer", passed
        assert passed.get("ngram") == "ngram_scorer", passed

    def test_it_is_guarded_by_the_flag(self):
        import ast

        guarded = [
            node
            for node in ast.walk(self.main_tree())
            if isinstance(node, ast.If)
            and any(
                isinstance(inner, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "sweep"
                    for target in inner.targets
                )
                and isinstance(inner.value, ast.Tuple)
                for inner in ast.walk(node)
            )
        ]
        assert guarded, "the sweep is set up unconditionally"
        assert any("interpolate" in ast.unparse(node.test) for node in guarded)

    def test_the_first_weight_is_the_reading(self):
        """
        `swept[0]` becomes `hypotheses` and so `hyp.wrd.trn`; the rest
        are written beside it. Reversed -- `swept[-1]` -- a sweep's
        reading would be its last weight while the recipe, the log and
        this file all say the first, and the WER gate would read a
        figure nobody asked it to.
        """
        import ast

        source = ast.unparse(self.main_tree())
        assert "swept[0][1]" in source, "the reading is not the first weight"
        assert "swept[1:]" in source, "the other weights are not written beside"


class TestTheMixingLevelReachesTheSweep:
    """
    **The flag that changes the quantity rather than a setting of it.**
    Per-word and sentence-level interpolation are different scores, so a
    level accepted by the argument check and dropped on the way to
    `interpolation_sweep` would report one quantity under the other's
    name -- and both are plausible figures in the same range, which is
    the failure shape this project pays most for.
    """

    def main_tree(self):
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[2] / "BenNevis" / "run" / "decode_k2.py"
        )
        module = ast.parse(source.read_text(encoding="utf-8"))
        return next(
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )

    def test_the_level_is_in_the_sweep_tuple(self):
        import ast

        tuple_node = next(
            node.value
            for node in ast.walk(self.main_tree())
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "sweep"
                for target in node.targets
            )
            and isinstance(node.value, ast.Tuple)
        )
        elements = [ast.unparse(node) for node in tuple_node.elts]
        assert elements[3] == "args.interpolate_level == 'word'", elements

    def test_it_reaches_the_sweep_as_per_word(self):
        import ast

        call = next(
            node
            for node in ast.walk(self.main_tree())
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "interpolation_sweep"
        )
        passed = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
        assert passed.get("per_word") == "per_word", passed

    def declaration(self):
        """
        The `add_argument("--interpolate-level", ...)` call's keywords.

        Read out of `main`, because the parser is built there and there
        is no builder to call -- the same route every other assertion in
        this file takes.
        """
        import ast

        call = next(
            node
            for node in ast.walk(self.main_tree())
            if isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--interpolate-level"
        )
        return {
            kw.arg: ast.literal_eval(kw.value)
            for kw in call.keywords
            if kw.arg in ("default", "choices")
        }

    def test_the_default_is_sentence(self):
        """
        Every interpolated reading on record was taken at sentence
        level, so a default that changed the quantity would re-interpret
        them. Read off the declaration rather than restated, and paired
        with the test below so the two cannot drift.
        """
        declared = self.declaration()
        assert declared["default"] == "sentence"
        assert set(declared["choices"]) == {"sentence", "word"}

    def test_the_declared_default_is_what_sweeps_per_sentence(self):
        """
        The other half, and the one that catches the quiet version of
        this: the tuple above compares against `"word"`, so the declared
        default has to be a value that comparison makes false. A default
        of `"word"` would pass every other test here and put every
        unqualified dispatch in the per-word lane.
        """
        import ast

        tuple_node = next(
            node.value
            for node in ast.walk(self.main_tree())
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "sweep"
                for target in node.targets
            )
            and isinstance(node.value, ast.Tuple)
        )
        compared = ast.unparse(tuple_node.elts[3])
        assert compared == "args.interpolate_level == 'word'", compared
        assert self.declaration()["default"] != "word"


class TestALevelWithNothingToMix:
    """
    **Refused rather than ignored.** A dispatch that asked for per-word
    mixing and did not ask for mixing at all would decode a single-model
    lane and report it -- a reading of something other than what was
    requested, which is this project's "wrong rather than broken" shape.
    """

    def test_a_level_without_a_weight_is_refused(self):
        complaint = rescoring_complaint(
            args(rescore_arpa="big.arpa.gz", interpolate_level="word")
        )
        assert complaint is not None
        assert "nothing is being mixed" in complaint

    def test_the_default_level_alone_is_fine(self):
        """
        The control: the level is always present, so refusing on its
        mere presence would refuse every decode this project runs.
        """
        assert rescoring_complaint(args()) is None
        assert rescoring_complaint(args(rescore_arpa="big.arpa.gz")) is None

    def test_a_level_with_a_weight_is_fine(self):
        assert (
            rescoring_complaint(
                args(
                    rescore_arpa="big.arpa.gz",
                    rescore_lm="lm.pt",
                    interpolate="0.5",
                    interpolate_level="word",
                )
            )
            is None
        )
