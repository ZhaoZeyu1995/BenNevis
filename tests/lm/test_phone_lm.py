"""
The phone n-gram of the MMI denominator.

Tier 1: standard library only.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import itertools
import math
from collections import defaultdict

import pytest

from BenNevis.lm.__main__ import main
from BenNevis.lm.phone import (
    BOS,
    EOS,
    build_phone_lm_text,
    expected_counts,
    pronunciations,
)

# A homophone, two pronunciations, a pronunciation that is a prefix of
# another word's, and a repeated phone.
LEXICON = [
    ("<UNK>", ("n",)),
    ("X", ("a",)),
    ("X", ("a", "b")),
    ("Y", ("b", "b")),
    ("Z", ("b",)),
]
TEXT = [["X", "Y"], ["Z"], ["X", "NOVEL", "X"]]
PHONES = {"<eps>": 0, "SIL": 1, "a": 2, "b": 3, "n": 4}


def phone_sequences(words, sil_prob):
    """Every phone sequence of a transcript and its probability."""
    prons = pronunciations(LEXICON, False)
    options = [prons.get(word, prons["<UNK>"]) for word in words]
    for chosen in itertools.product(*options):
        share = math.prod(1 / len(each) for each in options)
        for silences in itertools.product([0, 1], repeat=len(words) + 1):
            prob = share * math.prod(sil_prob if s else 1 - sil_prob for s in silences)
            sequence = ["SIL"] * silences[0]
            for phones, silence in zip(chosen, silences[1:]):
                sequence += [*phones, *["SIL"] * silence]
            if prob:
                yield sequence, prob


def counts(order=3, sil_prob=0.3):
    prons = pronunciations(LEXICON, False)
    return expected_counts(TEXT, prons, order, sil_prob, "SIL", "<UNK>")


@pytest.mark.parametrize("order", [2, 3, 4])
@pytest.mark.parametrize("sil_prob", [0.0, 0.3])
def test_counts_are_the_expectation_over_every_phone_sequence(order, sil_prob):
    want = defaultdict(float)
    for words in TEXT:
        for sequence, prob in phone_sequences(words, sil_prob):
            padded = [BOS, *sequence, EOS]
            for end in range(1, len(padded)):
                want[tuple(padded[max(0, end - order + 1) : end + 1])] += prob

    got = {
        (*history, phone): count
        for history, nexts in counts(order, sil_prob).items()
        for phone, count in nexts.items()
    }
    assert got == pytest.approx(dict(want))


def read(text):
    arcs, finals = defaultdict(dict), {}
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) == 2:
            finals[int(fields[0])] = float(fields[1])
        else:
            source, target, label, cost = fields
            arcs[int(source)][int(label)] = (int(target), float(cost))
    return arcs, finals


def test_every_state_is_a_distribution_and_no_arc_is_an_epsilon():
    arcs, finals = read(build_phone_lm_text(counts(), PHONES))
    states = set(arcs) | set(finals)
    assert states == set(range(len(states)))
    for state in states:
        mass = [cost for _, cost in arcs[state].values()]
        mass += [finals[state]] if state in finals else []
        assert sum(math.exp(-cost) for cost in mass) == pytest.approx(1)
        assert 0 not in arcs[state]


def test_it_accepts_every_phone_sequence_of_every_transcript():
    """Or the numerator would hold a path that the denominator does not."""
    arcs, finals = read(build_phone_lm_text(counts(), PHONES))
    for words in TEXT:
        for sequence, _ in phone_sequences(words, 0.3):
            state = 0
            for phone in sequence:
                state, _ = arcs[state][PHONES[phone]]
            assert state in finals


def test_the_first_word_is_not_scored_as_a_later_one():
    arcs, _ = read(build_phone_lm_text(counts(), PHONES))
    assert PHONES["n"] not in arcs[0]
    assert any(PHONES["n"] in nexts for nexts in arcs.values())


def test_position_suffixes_match_the_phone_table():
    prons = pronunciations(LEXICON, True)
    assert prons["X"] == [("a_S",), ("a_B", "b_E")]


def test_a_unigram_is_refused():
    with pytest.raises(ValueError, match="order"):
        counts(order=1)


def test_the_command_line_writes_the_same_text(tmp_path, capsys):
    (tmp_path / "text").write_text(
        "".join(f"utt{i} {' '.join(words)}\n" for i, words in enumerate(TEXT))
    )
    (tmp_path / "lexicon.txt").write_text(
        "".join(f"{word} {' '.join(phones)}\n" for word, phones in LEXICON)
    )
    (tmp_path / "optional_silence.txt").write_text("SIL\n")
    (tmp_path / "phones.txt").write_text(
        "".join(f"{p} {i}\n" for p, i in PHONES.items())
    )
    files = [str(tmp_path / name) for name in ("text", "lexicon.txt", "phones.txt")]
    main(
        ["phone-lm", "--sil-prob", "0.3", "--position-dependent-phones", "false"]
        + files
    )
    assert capsys.readouterr().out == build_phone_lm_text(counts(), PHONES)
