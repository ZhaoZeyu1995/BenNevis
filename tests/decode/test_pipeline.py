"""
Tests for the wiring between the decoder and a recipe.

The `.trn` tests are tier 1 -- they need nothing but the standard library,
and they cover the format that `decode_faster.sh`'s `awk` got wrong on an
empty hypothesis. The end-to-end test is tier 2 and is the strongest check
available without a trained model: a dictionary, an ARPA model and a
topology spec in, the right words out, with no Kaldi and no OpenFST
anywhere in the path.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest

from BenNevis.decode.pipeline import (
    format_trn,
    read_symbol_table,
    read_symbol_table_or_list,
    read_utt2spk,
    write_hyp_text,
    write_trn,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LANG = REPO_ROOT / "tests" / "golden" / "reference" / "yesno" / "lang"
YESNO = REPO_ROOT / "egs" / "yesno" / "asr" / "input"


class TestReaders:
    def test_a_symbol_table_reads(self, tmp_path):
        path = tmp_path / "words.txt"
        path.write_text("<eps> 0\nYES 1\nNO 2\n")
        assert read_symbol_table(path) == {"<eps>": 0, "YES": 1, "NO": 2}

    def test_a_malformed_line_is_skipped(self, tmp_path):
        path = tmp_path / "words.txt"
        path.write_text("<eps> 0\nrubbish\nYES 1\n")
        assert read_symbol_table(path) == {"<eps>": 0, "YES": 1}

    def test_utt2spk_reads(self, tmp_path):
        path = tmp_path / "utt2spk"
        path.write_text("utt1 spkA\nutt2 spkB\n")
        assert read_utt2spk(path) == {"utt1": "spkA", "utt2": "spkB"}


class TestTrnFormat:
    def test_the_form_is_words_then_bracketed_id(self):
        text = format_trn([("u1", ["YES", "NO"])], {"u1": "spk"})
        assert text == "YES NO (spk-u1)\n"

    def test_an_empty_hypothesis_keeps_its_line(self):
        """
        The case `decode_faster.sh` got wrong. Its `awk` stripped the id by
        searching for the first field's text, and with no fields that
        returned the whole line -- so a file name was scored as a
        transcription. The error *count* was the same either way, which is
        why the WER looked plausible while the output was nonsense.
        """
        assert format_trn([("u1", [])], {"u1": "spk"}) == " (spk-u1)\n"

    def test_a_missing_speaker_uses_the_utterance_id(self):
        """
        Rather than dropping the line. A shorter hypothesis than reference
        makes `score` refuse the whole comparison, which hides one odd
        utterance behind a total failure.
        """
        assert format_trn([("u1", ["YES"])], {}) == "YES (u1-u1)\n"

    def test_order_is_preserved(self):
        text = format_trn([("b", ["ONE"]), ("a", ["TWO"])], {"a": "s", "b": "s"})
        assert text.splitlines() == ["ONE (s-b)", "TWO (s-a)"]

    def test_no_hypotheses_gives_empty_text(self):
        assert format_trn([], {}) == ""

    def test_it_round_trips_through_read_trn(self, tmp_path):
        """
        `read_trn` is what scoring uses, so the two have to agree on the
        format rather than each being plausible on its own.
        """
        from BenNevis.utils.scoring import read_trn

        path = tmp_path / "hyp.wrd.trn"
        write_trn(
            [("u1", ["YES", "NO"]), ("u2", ["NO"])],
            {"u1": "s1", "u2": "s2"},
            path,
        )
        # `read_trn` keys on the whole bracketed id, not the utterance
        # alone -- and so does the reference `predict.py` writes, which is
        # what matters: the two have to agree, not match some other idea.
        assert read_trn(path) == {
            "s1-u1": ["YES", "NO"],
            "s2-u2": ["NO"],
        }

    def test_an_empty_hypothesis_round_trips_as_no_words(self, tmp_path):
        from BenNevis.utils.scoring import read_trn

        path = tmp_path / "hyp.wrd.trn"
        write_trn([("u1", [])], {"u1": "s1"}, path)
        assert read_trn(path) == {"s1-u1": []}

    def test_it_creates_the_directory(self, tmp_path):
        path = tmp_path / "deep" / "er" / "hyp.wrd.trn"
        write_trn([("u1", ["YES"])], {"u1": "s"}, path)
        assert path.is_file()


class TestEndToEnd:
    """
    A dictionary, an ARPA model and a topology spec in; the right words out.

    The strongest check available without a trained model, and the one that
    says the parts fit together: `BenNevis.lm` builds `L` and `G`,
    `BenNevis.topos` expands `T`, k2 composes and searches, and nothing in
    the path is Kaldi's or OpenFST's.
    """

    @pytest.fixture(scope="class")
    def lang(self, tmp_path_factory):
        """
        A language directory shaped like the one the recipe passes:
        `prepare_topo.sh` copies the base directory and adds `k2/`.

        The base reference directory has no `k2/`, and using it is what hid
        the bug this class now guards -- the test derived its token table
        the same way `build_graph` did, so both were wrong together and the
        test passed.
        """
        import shutil
        import subprocess
        import sys

        target = tmp_path_factory.mktemp("lang_ctc")
        for item in LANG.iterdir():
            if item.is_dir():
                shutil.copytree(item, target / item.name)
            else:
                shutil.copy(item, target / item.name)
        (target / "k2").mkdir()

        def topos(*args):
            return subprocess.run(
                [sys.executable, "-m", "BenNevis.topos", *args],
                capture_output=True,
                text=True,
                check=True,
                cwd=str(REPO_ROOT),
            ).stdout

        (target / "k2" / "tokens.txt").write_text(
            topos(
                "tokens",
                "ctc",
                str(target / "phones.txt"),
                "--no-eps",
                "--no-disambig",
            )
        )
        (target / "k2" / "phones.txt").write_text(
            topos("phones", str(target / "phones.txt"), "--no-disambig")
        )
        return target

    @pytest.fixture(scope="class")
    def graph(self, lang):
        pytest.importorskip("k2")
        from BenNevis.decode.pipeline import build_graph

        return build_graph(
            lang,
            YESNO / "lexicon.txt",
            YESNO / "task.arpabo",
            "ctc",
            sil_prob=0.0,
            position_dependent_phones=False,
        )

    @pytest.fixture(scope="class")
    def tokens(self, lang):
        """
        Read from `k2/tokens.txt`, which is what fixes the network's output
        indices -- deliberately *not* recomputed, so this fixture is an
        independent source rather than a copy of what is under test.
        """
        return read_symbol_table_or_list(lang / "k2" / "tokens.txt")

    @pytest.mark.k2
    def test_the_graph_is_not_trivial(self, graph):
        assert graph.num_arcs > 10
        assert graph.shape[0] > 2

    @pytest.mark.k2
    @pytest.mark.parametrize(
        "phones,expected",
        [
            (["Y", "E", "S"], ["YES"]),
            (["N", "O"], ["NO"]),
            (["Y", "E", "S", "N", "O"], ["YES", "NO"]),
            (["N", "O", "Y", "E", "S"], ["NO", "YES"]),
            (["N", "O", "N", "O"], ["NO", "NO"]),
        ],
    )
    def test_peaked_acoustics_decode_to_the_right_words(
        self, graph, tokens, phones, expected
    ):
        import torch

        from BenNevis.decode.decoder import decode

        ids = [tokens[phone] for phone in phones]
        logits = torch.full((1, len(ids), len(tokens)), -20.0)
        for frame, token in enumerate(ids):
            logits[0, frame, token] = 0.0

        out = decode(
            graph,
            logits.log_softmax(-1),
            torch.tensor([len(ids)], dtype=torch.int32),
        )
        idx2word = {
            index: word for word, index in read_symbol_table(LANG / "words.txt").items()
        }
        words = [idx2word[i] for i in out[0] if i in idx2word]
        assert words == expected

    @pytest.mark.k2
    def test_the_graph_input_alphabet_is_the_output_layer(self, graph, tokens):
        """
        Not phones. This is what the topology on the left buys, and getting
        it wrong would mean the decoder searching for labels the network
        never emits.
        """
        assert int(graph.labels.max()) < len(tokens)

    @pytest.mark.k2
    def test_the_graph_fits_the_networks_output_size(self, graph, tokens):
        """
        The invariant that would have caught the first real decoding
        failure. `k2/tokens.txt` fixes the number of output units, so the
        graph's largest input label must be the last of them -- the build
        had ten labels where the network emits seven, every one shifted by
        one, so the decoder read `<blk>` as `<eps>` and `Y` as `<UNK>`.
        """
        assert int(graph.labels.max()) == len(tokens) - 1

    @pytest.mark.k2
    def test_the_token_table_is_read_and_not_derived(self, lang):
        """
        Pins the rule in CLAUDE.md rather than the symptom: the table comes
        from the directory. A derived one carries `<eps>` and the
        disambiguation symbols, which the network does not emit.
        """
        from BenNevis.topos import build as topo_build
        from BenNevis.topos import spec as topo_spec

        on_disc = read_symbol_table_or_list(lang / "k2" / "tokens.txt")
        assert "<eps>" not in on_disc
        assert not any(token.startswith("#") for token in on_disc)

        derived_wrongly = topo_build.build_tokens(
            topo_spec.load("ctc"),
            topo_build.read_phone_table(lang / "phones.txt"),
        )
        assert len(derived_wrongly) != len(on_disc), (
            "the default derivation should differ from what prepare_topo.sh "
            "writes, or this test is not testing anything"
        )

    @pytest.mark.k2
    def test_a_phone_numbered_above_the_disambig_symbols_is_refused(self, tmp_path):
        """
        The threshold `compose_lg` strips by, against the list Kaldi uses.

        `fstrmsymbols` takes the explicit `disambig.int`; `compose_lg`
        zeroes every label at or above `first_disambig`. Those agree only
        while the `#` symbols are a contiguous suffix of `phones.txt`,
        which holds for both corpora here -- yesno 8..9 of 10,
        mini-librispeech 347..363 of 364 -- and is an assumption nothing
        checked. A phone sorted above them would be mapped to epsilon,
        leaving a graph that composes, a decoder that runs and
        transcriptions that are quietly wrong.
        """
        from BenNevis.decode.pipeline import build_graph

        (tmp_path / "words.txt").write_text("<eps> 0\nYES 1\n")
        # `Z` sits above `#0`, which is exactly the arrangement the
        # threshold cannot survive.
        (tmp_path / "phones.txt").write_text("<eps> 0\nY 1\n#0 2\nZ 3\n")
        with pytest.raises(ValueError, match="at or above the first"):
            build_graph(
                tmp_path,
                YESNO / "lexicon.txt",
                YESNO / "task.arpabo",
                "ctc",
            )

    @pytest.mark.k2
    def test_a_contiguous_suffix_of_disambig_symbols_is_accepted(self, tmp_path):
        """
        The guard must not fire on the real arrangement.

        Paired with the test above so the check is pinned in both
        directions: a guard that rejected every language directory would
        pass that test and break every recipe.
        """
        from BenNevis.decode.pipeline import build_graph

        (tmp_path / "words.txt").write_text("<eps> 0\nYES 1\n")
        (tmp_path / "phones.txt").write_text("<eps> 0\nY 1\nZ 2\n#0 3\n")
        # It gets past the symbol check and fails later, on the lexicon --
        # which is the point: the guard is not what stops it.
        with pytest.raises(Exception) as caught:
            build_graph(
                tmp_path,
                YESNO / "lexicon.txt",
                YESNO / "task.arpabo",
                "ctc",
            )
        assert "at or above the first" not in str(caught.value)

    @pytest.mark.k2
    def test_a_lang_dir_without_disambiguation_symbols_is_refused(self, tmp_path):
        """
        Without them the composition cannot be made determinisable, and the
        failure would otherwise appear much later as a graph that decodes
        badly.
        """
        from BenNevis.decode.pipeline import build_graph

        (tmp_path / "words.txt").write_text("<eps> 0\nYES 1\n")
        (tmp_path / "phones.txt").write_text("<eps> 0\nY 1\n")
        with pytest.raises(ValueError, match="no disambiguation symbols"):
            build_graph(
                tmp_path,
                YESNO / "lexicon.txt",
                YESNO / "task.arpabo",
                "ctc",
            )


class TestTierOneStaysTierOne:
    """
    `pipeline`'s `.trn` handling must import without k2.

    This file's tests are tier 1, and they failed on every platform
    because `BenNevis/decode/__init__.py` imported the k2-dependent
    submodules eagerly -- so importing `BenNevis.decode.pipeline` to format
    a transcription pulled in k2. A machine with k2 installed cannot see
    that, which is exactly why it needs a test rather than care.
    """

    def test_importing_pipeline_does_not_import_k2(self):
        """
        Run in a subprocess with k2 made unimportable, which is the only
        way to check this where k2 is installed.
        """
        import subprocess
        import sys

        program = (
            "import sys\n"
            "class Block:\n"
            "    def find_module(self, name, path=None):\n"
            "        if name == 'k2' or name.startswith('k2.'):\n"
            "            return self\n"
            "    def load_module(self, name):\n"
            "        raise ImportError('k2 is blocked for this test')\n"
            "sys.meta_path.insert(0, Block())\n"
            "from BenNevis.decode.pipeline import format_trn\n"
            "assert format_trn([('u', ['A'])], {'u': 's'}) == 'A (s-u)\\n'\n"
            "assert 'k2' not in sys.modules\n"
            "print('ok')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert result.returncode == 0, (
            f"importing BenNevis.decode.pipeline without k2 failed:\n"
            f"{result.stdout}\n{result.stderr}"
        )
        assert "ok" in result.stdout

    def test_the_package_exports_without_importing(self):
        """
        `__getattr__` has to cover everything `__all__` promises, or a name
        resolves on one import path and not another.
        """
        import BenNevis.decode as package

        for name in package.__all__:
            assert name in package._SOURCES, name


class TestSymbolTableOrList:
    """
    `k2/tokens.txt` is written as `symbol id` pairs and read by `Lang` with
    `read_keys`, which takes the *line order* as the id. Both readings must
    give the same answer, so this handles either shape and refuses a file
    where they would disagree.
    """

    def test_two_columns_are_trusted(self, tmp_path):
        path = tmp_path / "tokens.txt"
        path.write_text("<blk> 0\nY 1\nE 2\n")
        assert read_symbol_table_or_list(path) == {"<blk>": 0, "Y": 1, "E": 2}

    def test_one_column_is_numbered_by_position(self, tmp_path):
        path = tmp_path / "tokens.txt"
        path.write_text("<blk>\nY\nE\n")
        assert read_symbol_table_or_list(path) == {"<blk>": 0, "Y": 1, "E": 2}

    def test_the_two_shapes_agree(self, tmp_path):
        """
        The point of it: `Lang` and this must not disagree about which
        output unit a symbol is, or a checkpoint decodes as nonsense.
        """
        pairs = tmp_path / "a.txt"
        pairs.write_text("<blk> 0\nY 1\n")
        bare = tmp_path / "b.txt"
        bare.write_text("<blk>\nY\n")
        assert read_symbol_table_or_list(pairs) == read_symbol_table_or_list(bare)

    def test_ids_out_of_order_are_refused(self, tmp_path):
        path = tmp_path / "tokens.txt"
        path.write_text("<blk> 0\nY 5\n")
        with pytest.raises(ValueError, match="line order"):
            read_symbol_table_or_list(path)

    def test_blank_lines_are_skipped(self, tmp_path):
        path = tmp_path / "tokens.txt"
        path.write_text("<blk>\n\nY\n")
        assert read_symbol_table_or_list(path) == {"<blk>": 0, "Y": 1}


class TestWriteHypText:
    """
    Kaldi's `hyp.wrd.txt`: one utterance a line, the id then its words.

    **Our decode's output could not be aligned until this existed.**
    `run/align.sh` reads `<decode_dir>/hyp.wrd.txt`, and
    `decode_faster.sh` writes exactly that and derives its `.trn` from
    it -- while `decode_k2.py` wrote the `.trn` alone. So the only
    hypothesis the aligner could ever read was *Kaldi's*, which is why
    stage 9 pointed there, and why pointing it at ours failed on a
    missing file.

    It was found by the no-OpenFST proof run, which decoded to 30.35%
    and then could not align what it had just produced -- a gap no test
    had, because every test of the recipe reads shell as text and
    nothing in the text says which files a stage consumes.
    """

    def test_the_format_is_the_id_then_the_words(self, tmp_path):
        path = tmp_path / "hyp.wrd.txt"
        write_hyp_text([("u1", ["THE", "CAT"]), ("u2", ["A"])], path)
        assert path.read_text(encoding="utf-8") == "u1 THE CAT\nu2 A\n"

    def test_an_empty_hypothesis_is_the_id_alone(self, tmp_path):
        """
        **Not the whole line**, which is the shape of a defect this
        project has already paid for: `decode_faster.sh` stripped the id
        with `substr($0, index($0, $2))`, and with nothing decoded `$2`
        is unset, `index($0, "")` is 0 and `substr($0, 0)` returns the
        entire line -- so a file name was scored as a transcription. The
        error count matched either way and the transcription was a lie.
        """
        path = tmp_path / "hyp.wrd.txt"
        write_hyp_text([("u1", [])], path)
        assert path.read_text(encoding="utf-8") == "u1\n"

    def test_it_creates_the_directory(self, tmp_path):
        path = tmp_path / "deep" / "deeper" / "hyp.wrd.txt"
        write_hyp_text([("u1", ["A"])], path)
        assert path.is_file()

    def test_the_order_given_is_the_order_written(self, tmp_path):
        """
        `decode_k2.py` sorts by the scp's order before writing, so that
        `--nj` cannot change the bytes. This must not re-sort.
        """
        path = tmp_path / "hyp.wrd.txt"
        write_hyp_text([("u9", ["Z"]), ("u1", ["A"])], path)
        assert path.read_text(encoding="utf-8") == "u9 Z\nu1 A\n"


class TestTheAlignerCanReadOurDecode:
    """
    The coupling that was broken: the file `align.sh` reads is the file
    `decode_k2.py` writes.

    Asserted across the two rather than within either, because each was
    internally consistent -- the shell read a name nothing produced, and
    the Python produced a name nothing read.
    """

    def test_align_sh_and_decode_k2_agree_on_the_name(self):
        import re
        from pathlib import Path as _Path

        root = _Path(__file__).resolve().parent.parent.parent
        shell = (root / "BenNevis" / "run" / "align.sh").read_text(encoding="utf-8")
        wanted = set(re.findall(r"\$decode_dir/(hyp\.\S+)", shell))
        assert wanted, "align.sh no longer names a hypothesis file"
        decode = (root / "BenNevis" / "run" / "decode_k2.py").read_text(
            encoding="utf-8"
        )
        written = set(re.findall(r'output / "(hyp\.\S+?)"', decode))
        assert wanted <= written, (
            f"align.sh reads {sorted(wanted - written)} which "
            "decode_k2.py does not write, so our decode cannot be aligned"
        )
