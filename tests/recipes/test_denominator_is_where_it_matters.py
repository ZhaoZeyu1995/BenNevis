"""
The denominator graph is off for `ctc` and on for every other topology.

`egs/mini_librispeech/asr/run.sh` stage 5 passes
`loss.kwargs.use_den=false` for `ctc` alone, overriding the `use_den:
true` that every recipe's `conf/loss/graph.yaml` has carried since #30.
Nothing in the recipe said why and CLAUDE.md did not mention `use_den`
at all, so it read as an inconsistency to tidy away.

**It is neither an inconsistency nor a tuning choice: a free topology's
denominator is identically zero.** The CTC topology accepts every token
sequence, so the sum over all its paths is the whole probability mass a
per-frame softmax already normalises to one, and the log of that is
nought. Measured on a four-token fixture at 30 frames:

| topology | denominator `tot_scores` |
| --- | --- |
| **ctc** | **-2.2e-07** -- float noise |
| `2state` | 26.34 |
| `3state-skip` | 41.93 |
| `mmictc` | 10.52 |

So for `ctc` the subtraction is `num - 0` and computing it is pure
waste -- and not cheap waste: the denominator graph over
mini-librispeech's 364 phones is **133,590 arcs**, intersected against
the dense scores on every batch. For the constrained topologies the
denominator is substantial and is correctly on.

**Two things follow that are worth more than the flag.** The topology
zoo's eight readings *are* like for like on the objective, which looked
doubtful once the override was found: `num - den` is `num` for `ctc` to
float32, so the comparison holds. And "we train CTC without a
denominator" is not the gap to Kaldi's LF-MMI it appears to be --
Kaldi's denominator is a **4-gram phone language model**, a graph that
*constrains*, which is why its denominator carries information where a
free topology's cannot. Closing that gap means building a phone-LM
denominator, not setting this flag.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr"


def stage_five() -> str:
    text = (RECIPE / "run.sh").read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(r"if want_stage 5; then\n(.*?)\nfi\n", text, re.DOTALL)
    assert match, "stage 5 was not found"
    return "\n".join(
        line for line in match.group(1).splitlines() if not line.strip().startswith("#")
    )


class TestTheOverrideIsWhereItBelongs:
    def test_ctc_trains_without_the_denominator(self):
        commands = stage_five()
        ctc = [
            line
            for line in commands.splitlines()
            if "data.lang=data/lang_${topo}" in line and "use_den=false" in line
        ]
        assert ctc, (
            "stage 5 no longer turns the denominator off for ctc, so every "
            "batch would intersect a 133,590-arc graph to compute a number "
            "that is identically zero"
        )

    def test_exactly_one_invocation_turns_it_off(self):
        """
        One, because the other branch is every *constrained* topology,
        where the denominator is 10 to 42 nats rather than nought and
        turning it off would change the objective.
        """
        commands = stage_five()
        off = [line for line in commands.splitlines() if "use_den=false" in line]
        assert len(off) == 1, off

    def test_the_branch_is_on_the_topology_being_ctc(self):
        # Not on the model, the grammar or anything else: the reason is a
        # property of the topology's own graph.
        text = (RECIPE / "run.sh").read_text(encoding="utf-8")
        head = re.search(r"if want_stage 5; then(.{0,400})", text, re.DOTALL)
        assert head and 'topo} == "ctc"' in head.group(1), head.group(1)[:200]

    def test_the_config_still_asks_for_it(self):
        """
        The config's `true` is the right default: it is what every
        topology but one wants, and a recipe that forgot the override
        would be slow rather than wrong.
        """
        import yaml

        conf = yaml.safe_load(
            (RECIPE / "conf" / "loss" / "graph.yaml").read_text(encoding="utf-8")
        )
        assert conf["kwargs"]["use_den"] is True


@pytest.mark.k2
class TestAFreeTopologysDenominatorIsZero:
    """
    The arithmetic the override rests on, measured rather than asserted.
    """

    def test_ctc_scores_nought_and_a_constrained_topology_does_not(self, tmp_path):
        import k2
        import torch

        from BenNevis.core.lang import Lang
        from BenNevis.core.losses import GraphLoss
        from BenNevis.topos import build as topo_build
        from BenNevis.topos import spec as topo_spec

        (tmp_path / "k2").mkdir()
        (tmp_path / "phones").mkdir()
        (tmp_path / "phones.txt").write_text("<eps> 0\na 1\nb 2\nc 3\n")
        (tmp_path / "k2" / "phones.txt").write_text("<eps> 0\na 1\nb 2\nc 3\n")
        (tmp_path / "words.txt").write_text("<eps> 0\nA 1\nB 2\nC 3\n")
        (tmp_path / "phones" / "align_lexicon.int").write_text("1 1 1\n2 2 2\n3 3 3\n")
        arcs = "\n".join(f"0 0 {i} {i} 0.0" for i in (1, 2, 3)) + "\n0 0.0\n"
        torch.save(
            k2.arc_sort(k2.Fsa.from_openfst(arcs, acceptor=False)).as_dict(),
            tmp_path / "k2" / "L_inv.pt",
        )

        scored = {}
        for name in ("ctc", "2state"):
            spec = topo_spec.load(name)
            tokens = topo_build.build_tokens(
                spec, ["a", "b", "c"], with_eps=False, with_disambig=False
            )
            (tmp_path / "k2" / "tokens.txt").write_text(
                "".join(f"{token} {index}\n" for index, token in enumerate(tokens))
            )
            (tmp_path / "k2" / "topo.yaml").write_text(
                topo_spec.spec_path(name).read_text()
            )
            lang = Lang(str(tmp_path), load_topo=True, load_lexicon=True)
            loss = GraphLoss(lang, use_den=True, reduction="none")
            torch.manual_seed(0)
            frames = 30
            log_probs = torch.randn(2, frames, lang.num_nn_output).log_softmax(-1)
            lens = torch.tensor([frames, frames], dtype=torch.int32)
            total = loss.compute(
                loss.get_den_graph(2, torch.device("cpu")),
                loss.get_dense_fsa(log_probs, lens),
                torch.tensor([1, 1], dtype=torch.int32),
            )
            scored[name] = [float(v) for v in torch.atleast_1d(total)]

        for value in scored["ctc"]:
            assert abs(value) < 1e-4, (
                f"a free CTC topology's denominator came to {value}, not "
                f"nought -- the override in stage 5 rests on it being the "
                f"whole probability mass a softmax already normalises"
            )
        for value in scored["2state"]:
            assert value > 1.0, (
                f"a constrained topology's denominator came to {value}; if "
                f"this were nought too the flag would be vacuous everywhere "
                f"and the test above would prove nothing"
            )
