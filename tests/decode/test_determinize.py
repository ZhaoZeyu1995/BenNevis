"""
Tests for `fstdeterminizestar` in Python.

Tier 2. The standard here is an **exhaustive oracle**, not an agreement.

A transducer is a map from input strings to (weight, output string), and
determinisation must not change that map. On a graph small enough to
enumerate, the map is *known*: walk every path up to a bounded length,
collect each input string's paths, and the answer for that string is the
semiring sum of their weights -- the minimum in the tropical semiring and
the log-sum in the log one, which is the whole of what `--use-log=true`
changes. The determinised FST is input-deterministic and
input-epsilon-free, so reading its answer is a walk with no search.

Both branches are exercised by the same random draws, because whether a
transducer is functional is itself decided by the enumeration: where one
input string has paths with two different output strings, the input is
not determinisable and `determinize_star` must **raise** rather than
return something plausible. That is Kaldi's behaviour and the reason
`prepare_graph.sh` strips the disambiguation symbols *after*
determinising rather than before.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import math
from typing import Dict, List, Tuple

import pytest

k2 = pytest.importorskip("k2")
torch = pytest.importorskip("torch")

from BenNevis.decode.determinize import (  # noqa: E402
    ONE,
    ZERO,
    DeterminizationLimit,
    NotFunctionalError,
    StringRepository,
    _read_fsa,
    determinize_star,
    plus_log,
    plus_tropical,
)

pytestmark = pytest.mark.k2


def enumerate_map(
    fsa, epsilon: int, max_arcs: int
) -> Dict[Tuple[int, ...], List[Tuple[float, Tuple[int, ...]]]]:
    """
    Every (input string -> paths) the transducer accepts, by brute force.

    Bounded by arcs rather than by input length, because an epsilon arc
    consumes no input and an epsilon cycle would otherwise never end.
    """
    graph = _read_fsa(fsa, epsilon)
    found: Dict[Tuple[int, ...], List[Tuple[float, Tuple[int, ...]]]] = {}

    def walk(state, inputs, outputs, cost, depth):
        if graph.final_cost[state] != ZERO:
            found.setdefault(inputs, []).append(
                (cost + graph.final_cost[state], outputs)
            )
        if depth >= max_arcs:
            return
        for destination, output, arc_cost in graph.epsilon_arcs[state]:
            walk(destination, inputs, outputs + output, cost + arc_cost, depth + 1)
        for label, destination, output, arc_cost in graph.labelled_arcs[state]:
            walk(
                destination,
                inputs + (label,),
                outputs + output,
                cost + arc_cost,
                depth + 1,
            )

    walk(0, (), (), ONE, 0)
    return found


def read_deterministic(fsa, string: Tuple[int, ...]):
    """
    What a determinised FST says for one input string.

    No search: the result has at most one arc per input label and no
    input epsilons, so this is a walk. The final weight lives on an arc
    labelled -1, which is k2's finality, and that arc's output row
    carries the final string. Returns `(cost, output)`, or `None` when
    the string is rejected.
    """
    graph = _read_fsa(fsa, 0)
    finals = _final_outputs(fsa)
    state = 0
    cost = ONE
    output: Tuple[int, ...] = ()
    for label in string:
        step = [arc for arc in graph.labelled_arcs[state] if arc[0] == label]
        if not step:
            return None
        assert len(step) == 1, "the result is not input-deterministic"
        _label, destination, arc_output, arc_cost = step[0]
        state = destination
        output = output + arc_output
        cost += arc_cost
    if graph.final_cost[state] == ZERO:
        return None
    return cost + graph.final_cost[state], output + finals.get(state, ())


def _final_outputs(fsa) -> Dict[int, Tuple[int, ...]]:
    """Each state's output string on its arc labelled -1, if it has one."""
    arcs = fsa.arcs.values()
    aux = fsa.aux_labels
    if isinstance(aux, k2.RaggedTensor):
        splits = aux.shape.row_splits(1).tolist()
        values = aux.values.tolist()

        def row(index):
            return tuple(x for x in values[splits[index] : splits[index + 1]] if x > 0)

    else:
        flat = aux.detach().tolist()

        def row(index):
            return (flat[index],) if flat[index] > 0 else ()

    out: Dict[int, Tuple[int, ...]] = {}
    for index in range(arcs.shape[0]):
        if int(arcs[index, 2]) == -1:
            out[int(arcs[index, 0])] = row(index)
    return out


def random_transducer(generator, tie_output: bool = False) -> str:
    """
    A small transducer with input epsilons, shared input labels and
    weighted final states -- the shapes determinisation is about.

    `tie_output` makes each arc's output label its input label, which
    makes the transducer **functional by construction**: a path's output
    is then determined by its input string, so there is always something
    to determinise. Without it most random draws are non-functional --
    96 of 150 -- which exercises the refusal well and the construction
    badly, so both styles are drawn.
    """
    states = int(torch.randint(3, 7, (), generator=generator))
    inputs = int(torch.randint(2, 4, (), generator=generator))
    outputs = int(torch.randint(1, 4, (), generator=generator))
    lines = []
    for state in range(states - 1):
        for _ in range(int(torch.randint(1, 4, (), generator=generator))):
            destination = int(torch.randint(state + 1, states, (), generator=generator))
            label = int(torch.randint(1, inputs + 1, (), generator=generator))
            word = int(torch.randint(0, outputs + 1, (), generator=generator))
            if tie_output:
                word = label
            weight = round(float(torch.rand((), generator=generator)) * 2, 3)
            lines.append(f"{state} {destination} {label} {word} {weight}")
        if int(torch.randint(0, 3, (), generator=generator)) == 0:
            # An input epsilon, forward only: a zero-weight epsilon cycle
            # is a graph no determiniser terminates on and not a case
            # this is about.
            destination = int(torch.randint(state + 1, states, (), generator=generator))
            word = int(torch.randint(0, outputs + 1, (), generator=generator))
            if tie_output:
                # An epsilon consumes no input, so it may emit nothing if
                # the output is to stay a function of the input string.
                word = 0
            weight = round(float(torch.rand((), generator=generator)) * 2, 3)
            lines.append(f"{state} {destination} 0 {word} {weight}")
        if int(torch.randint(0, 3, (), generator=generator)) == 0:
            weight = round(float(torch.rand((), generator=generator)) * 2, 3)
            lines.append(f"{state} {weight}")
    lines.append(f"{states - 1} 0.0")
    return "\n".join(lines) + "\n"


def graph_from(text):
    return k2.arc_sort(k2.Fsa.from_openfst(text, acceptor=False))


class TestTheSemiring:
    def test_tropical_plus_is_the_minimum(self):
        assert plus_tropical(2.0, 3.0) == 2.0

    def test_log_plus_is_a_sum_of_probabilities(self):
        # Two paths each of probability 1/2 make one of probability 1.
        half = -math.log(0.5)
        assert plus_log(half, half) == pytest.approx(0.0)

    def test_log_plus_is_never_dearer_than_the_cheaper(self):
        """Which is what makes a normalised residual non-negative."""
        assert plus_log(1.0, 4.0) <= 1.0

    @pytest.mark.parametrize("plus", [plus_log, plus_tropical])
    def test_zero_is_the_identity(self, plus):
        assert plus(ZERO, 3.0) == 3.0
        assert plus(3.0, ZERO) == 3.0


class TestTheStringRepository:
    def test_the_empty_sequence_is_zero(self):
        assert StringRepository().sequence(0) == ()

    def test_an_output_epsilon_appends_nothing(self):
        """
        Which is why a graph whose arcs mostly emit no word costs this
        almost nothing: most successors are the identity.
        """
        strings = StringRepository()
        one = strings.successor(0, (5,))
        assert strings.successor(one, ()) == one

    def test_equal_sequences_share_an_id(self):
        strings = StringRepository()
        assert strings.intern((1, 2)) == strings.intern((1, 2))

    def test_a_prefix_can_be_removed(self):
        strings = StringRepository()
        both = strings.successor(strings.successor(0, (4,)), (9,))
        assert strings.sequence(strings.remove_prefix(both, 1)) == (9,)


class TestAgainstAnExhaustiveEnumeration:
    """
    The map from input strings to (weight, output) must not change.

    This is the whole correctness claim, and it is checked as an oracle
    rather than as an agreement: on a graph small enough to enumerate,
    every input string's answer is *known*. Both semirings are tested,
    because which `Plus` combines paths sharing an input string is the
    only thing `--use-log=true` changes and it changes every weight.
    """

    #: How many arcs a brute-force path may use. Bounded by arcs rather
    #: than by input length, since an epsilon consumes no input.
    MAX_ARCS = 9

    @staticmethod
    def functional(found):
        """
        Whether every input string has one output string.

        The property the disambiguation symbols exist to give `L o G`,
        and the one `determinize_star` refuses without.
        """
        for paths in found.values():
            outputs = {output for _cost, output in paths}
            if len(outputs) > 1:
                return False
        return True

    @pytest.mark.parametrize("tie_output", [False, True])
    @pytest.mark.parametrize("use_log", [False, True])
    def test_it_preserves_every_input_string(self, use_log, tie_output):
        plus = plus_log if use_log else plus_tropical
        generator = torch.Generator().manual_seed(20261130)
        compared = 0
        refused = 0
        strings_checked = 0
        for _trial in range(150):
            text = random_transducer(generator, tie_output=tie_output)
            try:
                fsa = graph_from(text)
            except (RuntimeError, ValueError):
                continue
            if fsa.num_arcs == 0:
                continue
            found = enumerate_map(fsa, 0, self.MAX_ARCS)
            if not found:
                continue
            if not self.functional(found):
                # Not determinisable, and that must be said rather than
                # answered. Kaldi stops here too.
                with pytest.raises(NotFunctionalError):
                    determinize_star(fsa, use_log=use_log, epsilon=0)
                refused += 1
                continue
            try:
                out = determinize_star(fsa, use_log=use_log, epsilon=0)
            except DeterminizationLimit:
                continue
            compared += 1
            for string, paths in found.items():
                if len(string) >= self.MAX_ARCS:
                    # The enumeration's bound may have cut paths this
                    # string could still take, so its total is not known.
                    continue
                total = ZERO
                for cost, _output in paths:
                    total = plus(total, cost)
                expected_output = paths[0][1]
                got = read_deterministic(out, string)
                assert got is not None, (string, text)
                strings_checked += 1
                # **float32**, because that is what a k2 arc weight is and
                # what Kaldi's `BaseFloat` is: the construction computes
                # in double and stores the result single, so 0.479 + 1.29
                # reads back as 1.76900008. This is the storage's
                # resolution rather than accumulated error, and it does
                # not grow with the path.
                assert got[0] == pytest.approx(total, abs=1e-5), (string, text)
                assert got[1] == expected_output, (string, text)
        assert compared > 30, f"only {compared} transducers were determinised"
        assert strings_checked > 100, f"only {strings_checked} strings compared"
        if not tie_output:
            # The untied draws are mostly non-functional, which is what
            # makes them the ones that exercise the refusal.
            assert refused > 3, f"only {refused} draws exercised the refusal"

    @pytest.mark.parametrize("use_log", [False, True])
    def test_it_rejects_what_the_input_rejects(self, use_log):
        """
        The other half of preserving a map: a string the input does not
        accept must not become accepted. Determinisation that merged two
        states too eagerly would show up here and nowhere else.
        """
        generator = torch.Generator().manual_seed(7)
        rejections = 0
        for _trial in range(80):
            text = random_transducer(generator)
            try:
                fsa = graph_from(text)
            except (RuntimeError, ValueError):
                continue
            if fsa.num_arcs == 0:
                continue
            found = enumerate_map(fsa, 0, self.MAX_ARCS)
            if not found or not self.functional(found):
                continue
            try:
                out = determinize_star(fsa, use_log=use_log, epsilon=0)
            except DeterminizationLimit:
                continue
            for first in range(1, 4):
                for second in range(1, 4):
                    string = (first, second)
                    if string in found:
                        continue
                    if any(key[: len(string)] == string for key in found):
                        # A prefix of something longer: legitimately
                        # walkable, just not final here.
                        continue
                    assert read_deterministic(out, string) is None, (string, text)
                    rejections += 1
        assert rejections > 20, f"only {rejections} rejections were checked"


class TestTheResultIsDeterministic:
    """
    What determinisation is *for*, asserted directly rather than implied.

    The oracle above would pass for an algorithm that returned its input
    unchanged on a graph that happened to be deterministic already, so
    these pin the property on a graph that is not.
    """

    #: Two arcs out of state 0 sharing input label 1, with different
    #: destinations, weights and words. This is the flower in miniature:
    #: the shape that gives mini-librispeech's state 0 its 208,941 arcs
    #: over 106 distinct labels.
    SHARED = "0 1 1 7 0.5\n0 2 1 7 0.25\n1 3 2 0 0.0\n2 3 2 0 0.0\n3\n"

    def test_the_input_really_is_non_deterministic(self):
        """Without this the test below says nothing."""
        graph = _read_fsa(graph_from(self.SHARED), 0)
        labels = [arc[0] for arc in graph.labelled_arcs[0]]
        assert len(labels) != len(set(labels))

    @pytest.mark.parametrize("use_log", [False, True])
    def test_no_state_has_two_arcs_with_one_input_label(self, use_log):
        out = determinize_star(graph_from(self.SHARED), use_log=use_log, epsilon=0)
        graph = _read_fsa(out, 0)
        for state in range(graph.num_states):
            labels = [arc[0] for arc in graph.labelled_arcs[state]]
            assert len(labels) == len(set(labels)), state

    @pytest.mark.parametrize("use_log", [False, True])
    def test_there_are_no_input_epsilons(self, use_log):
        """
        **Where this differs from Kaldi deliberately.** Its `Output`
        writes a multi-label output string as a chain of states joined by
        input epsilons, because an OpenFST arc carries one output label;
        a ragged `aux_labels` carries the string on its own arc, so
        nothing is invented and the decoder's non-emitting closure has
        nothing to do.
        """
        out = determinize_star(graph_from(self.SHARED), use_log=use_log, epsilon=0)
        labels = out.arcs.values()[:, 2].tolist()
        assert 0 not in labels

    def test_it_merges_the_shared_label(self):
        out = determinize_star(graph_from(self.SHARED), use_log=False, epsilon=0)
        assert out.num_arcs < graph_from(self.SHARED).num_arcs

    def test_the_common_word_is_hoisted_onto_the_merged_arc(self):
        """
        Both branches emit word 7, so it is the subset's common prefix
        and rides the arc into it -- which is why a determinised graph
        emits words *later* than the flower does, and the reason the
        alignment timing note in CLAUDE.md applies to this as well as to
        the lexicon tree.
        """
        out = determinize_star(graph_from(self.SHARED), use_log=False, epsilon=0)
        first = [
            index
            for index in range(out.num_arcs)
            if int(out.arcs.values()[index, 0]) == 0
        ]
        assert len(first) == 1
        # Indexing a ragged `aux_labels` gives that arc's row as a
        # plain tensor, not another ragged.
        row = out.aux_labels[first[0]].tolist()
        assert [int(x) for x in row if x > 0] == [7]

    def test_the_tropical_weight_is_the_cheaper_branch(self):
        out = determinize_star(graph_from(self.SHARED), use_log=False, epsilon=0)
        assert float(-out.scores[0]) == pytest.approx(0.25)

    def test_the_log_weight_is_the_sum_of_the_branches(self):
        """
        Which is the whole of `--use-log=true`: 0.5 and 0.25 as costs are
        two probabilities, and the arc carries their sum rather than the
        better of them.
        """
        out = determinize_star(graph_from(self.SHARED), use_log=True, epsilon=0)
        assert float(-out.scores[0]) == pytest.approx(plus_log(0.5, 0.25))


class TestItRefusesWhatItCannotDo:
    def test_a_non_functional_transducer_is_named_rather_than_answered(self):
        """
        One input label reaching two states with different words, which
        is the shape the disambiguation symbols exist to prevent. Kaldi
        stops here too.
        """
        text = "0 1 1 7 0.5\n0 2 1 8 0.25\n1 3 2 0 0.0\n2 3 2 0 0.0\n3\n"
        with pytest.raises(NotFunctionalError, match="not determinisable"):
            determinize_star(graph_from(text), epsilon=0)

    def test_a_state_limit_is_enforced(self):
        """
        Kaldi's `max_states`, with Kaldi's reason: a non-determinisable
        input is better reported than paged out.
        """
        text = "0 1 1 0 0.5\n1 2 2 0 0.25\n2 3 3 0 0.125\n3\n"
        with pytest.raises(DeterminizationLimit, match="passed 2 states"):
            determinize_star(graph_from(text), max_states=2)

    def test_an_epsilon_cycle_that_keeps_improving_is_refused(self):
        """
        A closure whose weight never settles. Bounded rather than looped
        on, because the symptom otherwise is a hang -- which is the graph
        probe's documented failure mode and the hardest kind to read.
        """
        text = "0 1 0 0 0.0\n1 0 0 0 0.0\n0 2 1 5 0.5\n2\n"
        with pytest.raises(DeterminizationLimit, match="epsilon cycle"):
            determinize_star(graph_from(text), max_expansions=50)


class TestTheEpsilonLabelIsGiven:
    """
    Not assumed to be 0, because on a k2 topology's input side it is not.

    `k2/tokens.txt` numbers `<blk>` as 0 and has no `<eps>` at all, so a
    determiniser that hardcoded 0 would treat every blank as an epsilon
    -- removing them from the input alphabet and producing a graph that
    composes and decodes and is quietly wrong. The same mistake was
    available to `weight_of_label_sequence` and is why it takes the label
    as an argument too.
    """

    #: Label 1 is the epsilon under one reading and label 0 under the
    #: other, which is the k2 topology's numbering against OpenFST's.
    #: Every output label is 0, so the graph is functional whichever way
    #: it is read and the only thing that changes is the machine.
    TEXT = "0 1 1 0 0.5\n1 2 0 0 0.25\n0 2 0 0 1.5\n2 0.0\n"

    def test_treating_label_one_as_epsilon_removes_it(self):
        out = determinize_star(graph_from(self.TEXT), epsilon=1, use_log=False)
        assert 1 not in out.arcs.values()[:, 2].tolist()

    def test_treating_label_zero_as_epsilon_keeps_label_one(self):
        """The same graph read the other way: a different machine."""
        out = determinize_star(graph_from(self.TEXT), epsilon=0, use_log=False)
        assert 1 in out.arcs.values()[:, 2].tolist()

    def test_the_two_readings_disagree(self):
        """
        Which is the point: if they agreed, the argument would be
        decorative and a hardcoded 0 would be harmless.
        """
        one = determinize_star(graph_from(self.TEXT), epsilon=1, use_log=False)
        zero = determinize_star(graph_from(self.TEXT), epsilon=0, use_log=False)
        assert sorted(one.arcs.values()[:, 2].tolist()) != sorted(
            zero.arcs.values()[:, 2].tolist()
        )
