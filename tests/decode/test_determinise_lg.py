"""
Sharing word prefixes in the decoding graph.

`compose_lg(determinise=True)` has to change how the graph is laid out
and nothing about what it says: the same words at the same cost, with one
arc where several words begin with the same phone.
"""

import itertools

import pytest

torch = pytest.importorskip("torch")
k2 = pytest.importorskip("k2")

from BenNevis.decode.graph import (  # noqa: E402
    LabelProbe,
    compose_lg,
    load_openfst_text,
)
from BenNevis.decode.viterbi import SearchGraph, ViterbiDecoder  # noqa: E402
from BenNevis.lm import build_fst_text, read_arpa  # noqa: E402
from BenNevis.lm.lexicon import build_disambig_fst_text  # noqa: E402

pytestmark = pytest.mark.k2

#: Three words sharing a prefix, two homophones of one of them, and a word that
#: is itself a prefix of another: everything the disambiguation symbols are for.
#: The grammar has no bigram for `KAT` or `CATT`, so both lead to one state.
LEXICON = [
    ("SIL", ("SIL",)),
    ("CAT", ("K", "AE", "T")),
    ("KAT", ("K", "AE", "T")),
    ("CATT", ("K", "AE", "T")),
    ("CAB", ("K", "AE", "B")),
    ("CATS", ("K", "AE", "T", "S")),
    ("AT", ("AE", "T")),
]

ARPA = """\\data\\
ngram 1=8
ngram 2=4

\\1-grams:
-99 <s> -0.3
-0.9 </s>
-0.7 CAT -0.2
-1.1 KAT
-1.3 CATT
-0.8 CAB -0.4
-0.9 CATS
-1.0 AT

\\2-grams:
-0.4 <s> CAT
-0.5 CAT AT
-0.6 CAB CATS
-0.3 CAB </s>

\\end\\
"""

PHONES = ["<eps>", "SIL", "K", "AE", "T", "B", "S", "#0", "#1", "#2", "#3", "#4"]
SPOKEN = ["CAT", "KAT", "CATT", "CAB", "CATS", "AT"]
WORDS = ["<eps>", "SIL", *SPOKEN, "#0", "<s>", "</s>"]


@pytest.fixture(scope="module")
def graphs(tmp_path_factory):
    """The same inputs composed both ways, as (plain, determinised)."""
    arpa = tmp_path_factory.mktemp("lm") / "lm.arpa"
    arpa.write_text(ARPA, encoding="utf-8")
    words = {word: index for index, word in enumerate(WORDS)}
    phones = {phone: index for index, phone in enumerate(PHONES)}

    def build(determinise):
        return compose_lg(
            load_openfst_text(
                build_disambig_fst_text(LEXICON, words, phones, sil_prob=0.5)
            ),
            load_openfst_text(build_fst_text(read_arpa(arpa), words)),
            phones["#0"],
            determinise=determinise,
        )

    return build(False), build(True)


def arcs_beginning(graph, phone):
    """How many arcs leave the start state on one phone."""
    arcs = graph.arcs.values()
    return int(((arcs[:, 0] == 0) & (arcs[:, 2] == PHONES.index(phone))).sum())


def test_words_with_one_prefix_share_its_arc(graphs):
    """
    Five words begin with `K`, and `CAT` can also follow `<s>` without
    backing off. So the plain graph offers six `K` arcs at the start and
    the determinised one two: its own, and the one behind the back-off.
    """
    plain, shared = graphs
    assert arcs_beginning(plain, "K") == 6
    assert arcs_beginning(shared, "K") == 2


def test_no_disambiguation_symbol_or_epsilon_survives(graphs):
    _plain, shared = graphs
    labels = shared.labels
    assert int((labels >= PHONES.index("#0")).sum()) == 0
    assert int((labels == 0).sum()) == 0


def test_every_word_sequence_keeps_its_cost(graphs):
    """
    Including the dearer of two homophones. A decode's best path never needs
    it, so only this test and rescoring notice when it is missing.
    """
    plain, shared = (LabelProbe(k2.invert(graph), epsilon=0) for graph in graphs)
    for length in (1, 2, 3):
        for sentence in itertools.product(SPOKEN, repeat=length):
            ids = [WORDS.index(word) for word in sentence]
            wanted = plain.weight(ids)
            assert wanted is not None
            assert shared.weight(ids) == pytest.approx(wanted, abs=1e-4), sentence


def test_every_decode_is_unchanged(graphs):
    """
    An exhaustive search of both must find the same words at the same
    cost. The acoustics are random, so the winning path moves between
    draws, and the test checks that it did.
    """
    plain, shared = (
        ViterbiDecoder(SearchGraph.from_fsa(graph), beam=1e6, max_active=10**6)
        for graph in graphs
    )
    generator = torch.Generator().manual_seed(20261230)
    seen = set()
    for _ in range(60):
        scores = torch.randn(7, PHONES.index("#0"), generator=generator) * 3
        log_probs = scores.log_softmax(-1)
        expected = plain.decode(log_probs)
        assert shared.decode(log_probs) == expected
        assert shared.best_cost == pytest.approx(plain.best_cost, abs=1e-4)
        seen.add(tuple(expected))
    assert len(seen) > 5
