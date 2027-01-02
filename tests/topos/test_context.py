"""
Context-dependent topologies, against the context-free ones they refine.

Tier 1.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2027
"""

from collections import Counter, defaultdict

import pytest

from BenNevis.topos import context as ctx
from BenNevis.topos import spec as topo_spec
from BenNevis.topos.build import expand

PHONES = ["SIL", "A0", "A1", "B"]


def tied(counts, phones=PHONES, min_count=10, position_dependent=False):
    return ctx.tie(counts, phones, ["SIL"], min_count, position_dependent, "SIL")


#: `B` is common after `A` and after silence, and seen twice after itself.
COUNTS = {
    ("<s>",): {"B": 20, "A1": 20},
    ("A1",): {"B": 30, "</s>": 9},
    ("B",): {"B": 2, "A1": 40, "A0": 3, "SIL": 50},
    ("SIL",): {"B": 10},
}


class TestTying:
    def test_a_common_pair_has_its_own_unit_and_a_rare_one_shares(self):
        units = tied(COUNTS).units
        assert units["A"]["B"] == "A/B"
        # 20 from the start of an utterance and 10 after silence are one
        # context. Giving it a unit would leave the shared one two examples.
        assert units["SIL"]["B"] == units["B"]["B"] == "B"

    def test_the_shared_unit_keeps_enough_to_be_trained(self):
        counts = {("A1",): {"B": 30}, ("B",): {"B": 25}, ("SIL",): {"B": 12}}
        units = tied(counts).units
        assert (units["A"]["B"], units["B"]["B"], units["SIL"]["B"]) == (
            "A/B",
            "B/B",
            "B",
        )

    def test_a_rare_stress_joins_the_commonest_one(self):
        units = tied(COUNTS).units
        assert units["B"]["A0"] == units["B"]["A1"] == "B/A1"

    def test_silence_ignores_what_came_before(self):
        units = tied(COUNTS).units
        assert {row["SIL"] for row in units.values()} == {"SIL"}

    def test_word_position_is_dropped_only_where_phones_carry_it(self):
        phones = ["SIL", "B_B", "B_E", "B_S"]
        counts = {("B_B",): {"B_E": 50}, ("SIL",): {"B_B": 50, "B_S": 50}}
        units = tied(counts, phones, position_dependent=True).units
        assert {units["SIL"][phone] for phone in phones[1:]} == {"SIL/B"}
        assert {units["B"][phone] for phone in phones[1:]} == {"B"}
        kept = tied(counts, phones)
        assert kept.classes["B_E"] == "B_E"

    def test_word_position_can_be_kept(self):
        phones = ["SIL", "A0_B", "A1_B", "A0_E", "A1_E", "A1_S", "Z_E"]
        counts = {
            ("SIL",): {"A1_B": 50, "A0_B": 3, "A1_S": 4},
            ("A1_B",): {"A1_E": 30, "A0_E": 25},
            ("A0_E",): {"A1_B": 40},
        }
        context = ctx.tie(counts, phones, ["SIL"], 10, True, "SIL", keep_position=True)
        assert set(context.units) == {"SIL", "A", "Z"}
        # Position tells these apart and stress does where both are common.
        row = context.units["A"]
        assert (row["A1_B"], row["A1_E"], row["A0_E"]) == ("A1_B", "A1_E", "A0_E")
        # A rare stress joins one in its own position, and a rare position
        # joins the phone's commonest variant.
        assert context.units["SIL"]["A0_B"] == "SIL/A1_B"
        assert context.units["SIL"]["A1_S"] == "SIL/A1_B"
        assert row["Z_E"] == "Z_E"

    def test_every_phone_has_a_unit_after_every_context(self):
        context = tied({})
        assert set(context.units) == {"SIL", "A", "B"}
        assert all(set(row) == set(PHONES) for row in context.units.values())

    def test_it_survives_the_file(self, tmp_path):
        context = tied(COUNTS)
        assert ctx.load_context(tmp_path) is None
        context.write(tmp_path / ctx.CONTEXT_FILE)
        assert ctx.load_context(tmp_path) == context


def readings(arcs, finals, length):
    """How many paths take each sequence of (token, phone entered) pairs."""
    leaving = defaultdict(list)
    for src, dst, token, phone in arcs:
        leaving[src].append((dst, (token, phone)))
    paths = Counter({(0, ()): 1})
    for _ in range(length):
        onward = Counter()
        for (state, labels), count in paths.items():
            for dst, label in leaving[state]:
                onward[dst, labels + (label,)] += count
        paths = onward
    found = Counter()
    for (state, labels), count in paths.items():
        if state in finals:
            found[labels] += count
    return found


def relabel(labels, context):
    """A context-free path with each token's phone put in its context."""
    unit, before, out = None, context.start, []
    for token, phone in labels:
        if phone != "<eps>":
            unit, before = context.units[before][phone], context.classes[phone]
        if token != "<blk>":
            token = f"{unit}_{token.rsplit('_', 1)[1]}"
        out.append((token, phone))
    return tuple(out)


@pytest.mark.parametrize("topo", ["mmictc", "mmictc-1"])
def test_it_is_the_plain_topology_with_each_token_given_its_context(topo):
    """Every path up to five frames long, one for one."""
    topology = topo_spec.load(topo)
    context = tied(COUNTS)
    plain = expand(topology, "k2", PHONES)
    dependent = ctx.expand_with_context(topology, "k2", context)
    for length in range(1, 6):
        want = Counter()
        for labels, count in readings(*plain, length).items():
            want[relabel(labels, context)] += count
        assert readings(*dependent, length) == want
    assert {arc[2] for arc in dependent[0]} == set(
        ctx.context_tokens(topology, context)
    )


def test_a_topology_that_skips_the_hub_is_refused():
    with pytest.raises(ValueError, match="cannot take a phone context"):
        ctx.expand_with_context(topo_spec.load("ctc"), "k2", tied(COUNTS))


def test_another_phone_table_is_refused():
    with pytest.raises(ValueError, match="another phone table"):
        ctx.build_k2_text(
            topo_spec.load("mmictc"),
            "k2",
            ["<eps>", "SIL", "Z"],
            isymbols={},
            osymbols={},
            context=tied(COUNTS),
        )
