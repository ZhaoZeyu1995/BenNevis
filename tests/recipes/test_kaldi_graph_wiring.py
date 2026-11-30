"""
Tests for stage 11, which decodes against Kaldi's own TLG.

Tier 1. The stage exists to hold the graph identical and measure the
search alone, so what these tests pin is that it reads *Kaldi's* graph and
builds none of its own -- and that it is off unless asked for, because it
is a second full decode of the same posteriors and the scheduled nightly
must cost what it did.

The shape of the tests is `test_closure_beam_wiring.py`'s, for the reason
that file gives: an unasserted call site is how a flag comes to be passed
by a recipe and dropped by the script, which looks right from both ends.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"

#: The recipes carrying stage 11, and where each keeps its decoding graph.
RECIPES = {
    "egs/mini_librispeech/asr": "data/lang_test_tgsmall_${topo}",
    "egs/yesno/asr": "data/lang_test_tg_${topo}",
}


def run_sh(recipe: str) -> str:
    return (REPO_ROOT / recipe / "run.sh").read_text()


def stage(text: str, number: int) -> str:
    """
    One stage's body, with comment lines stripped.

    Comments are stripped because a test for a command name that matched
    it inside a comment is a defect this project has already shipped:
    `test_it_moved_rather_than_vanished` passed for a stage that no longer
    ran `local/format_lms.sh`, having matched the comment explaining why.
    """
    guard = f"if [ ${{stage}} -le {number} ] && [ ${{stop_stage}} -ge {number} ]; then"
    start = text.index(guard)
    rest = text[start + len(guard) :]
    end = rest.index("\nfi\n")
    body = rest[:end]
    return "\n".join(
        line for line in body.splitlines() if not line.lstrip().startswith("#")
    )


class TestEveryRecipeWithStageEleven:
    @pytest.mark.parametrize("recipe", sorted(RECIPES))
    def test_it_is_off_by_default(self, recipe):
        """
        A second full decode is not something a scheduled run should start
        paying for because a stage was added.
        """
        assert re.search(r"^kaldi_graph=false$", run_sh(recipe), re.MULTILINE)

    @pytest.mark.parametrize("recipe", sorted(RECIPES))
    def test_it_reads_kaldis_graph_and_kaldis_token_table(self, recipe):
        body = stage(run_sh(recipe), 11)
        assert "--kaldi-graph" in body
        assert "--kaldi-tokens" in body
        lang = RECIPES[recipe]
        assert f"graph_lang={lang}" in body
        assert '"${graph_lang}/tokens.txt"' in body

    @pytest.mark.parametrize("recipe", sorted(RECIPES))
    def test_it_prints_the_graph_stage_four_built(self, recipe):
        """
        `fstprint` on the recipe's own `TLG.fst`, not on a graph from
        anywhere else -- the whole claim is that this is the graph
        `decode-faster` reads in stage 7.
        """
        body = stage(run_sh(recipe), 11)
        assert 'fstprint "${graph_lang}/TLG.fst"' in body

    @pytest.mark.parametrize("recipe", sorted(RECIPES))
    def test_it_builds_no_graph_of_its_own(self, recipe):
        """
        No `--lexicon` and no `--arpa`, so the settings trap stage 10 has
        to be checked for cannot arise here. `decode_k2.py` refuses them
        alongside `--kaldi-graph` rather than ignoring them, and this is
        the other half of that: the recipe does not pass them.
        """
        body = stage(run_sh(recipe), 11)
        assert "--lexicon" not in body
        assert "--arpa" not in body

    @pytest.mark.parametrize("recipe", sorted(RECIPES))
    def test_it_decodes_into_a_directory_of_its_own(self, recipe):
        """
        Beside `dec_k2_${x}`, never into it: that is the directory the WER
        ledger gate reads, and a run comparing two graphs must not leave
        the gate reading whichever decode happened to be last.
        """
        body = stage(run_sh(recipe), 11)
        assert "dec_k2_${x}_kaldigraph" in body

    @pytest.mark.parametrize("recipe", sorted(RECIPES))
    def test_it_deletes_the_printed_graph(self, recipe):
        """
        334MB on mini-librispeech, read once and never again. Removed on
        the failure paths too, which is why the count is above one.
        """
        body = stage(run_sh(recipe), 11)
        assert body.count('rm -f "${printed}"') >= 3

    @pytest.mark.parametrize("recipe", sorted(RECIPES))
    def test_it_says_what_is_missing_rather_than_failing_inside_openfst(self, recipe):
        body = stage(run_sh(recipe), 11)
        assert "command -v fstprint" in body


class TestTheWorkflowForwardsIt:
    def test_the_dispatch_takes_it(self):
        assert "kaldi_graph:" in WORKFLOW.read_text()

    def test_it_is_blank_on_a_scheduled_run(self):
        """
        So the scheduled yesno nightly costs exactly what it did. A
        default of "true" would have added a second decode to every run
        from the day this landed.
        """
        text = WORKFLOW.read_text()
        assert "KALDI_GRAPH: ${{ github.event.inputs.kaldi_graph || '' }}" in text

    def test_the_decode_job_passes_it_only_when_set(self):
        text = WORKFLOW.read_text()
        assert 'if [ -n "${KALDI_GRAPH}" ]; then' in text
        assert 'opts+=(--kaldi_graph "${KALDI_GRAPH}")' in text
