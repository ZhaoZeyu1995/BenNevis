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
