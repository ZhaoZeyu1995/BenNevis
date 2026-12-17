"""
The language model's training entry point.

**What is gated here is the wiring, not the perplexity.** A language
model's quality takes a corpus and a GPU; what tier 1 can establish is
that the corpus is streamed rather than held, that a batch's padding is
what the model will be told it is, and that the artefact a run writes is
one the scorer can load. Each of those fails silently -- a held corpus
fails only at 1.4GiB, a wrong padding trains a slightly worse model, and
a checkpoint missing its tokeniser pairs a model with the wrong indices
and produces a plausible perplexity for nothing.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import gzip

import pytest

from BenNevis.run.train_lm import batches, build_parser, stream_sentences

SENTENCES = ["THE CAT SAT ON THE MAT", "A DOG BARKED", "THE MAT WAS FLAT"]


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "lm.txt"
    path.write_text("\n".join(SENTENCES) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def gzipped(tmp_path):
    path = tmp_path / "lm.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(SENTENCES) + "\n")
    return path


class TestTheCorpusIsStreamed:
    """
    `librispeech-lm-norm.txt.gz` is 1,437MiB compressed and some 40
    million sentences. A list of its lines is several times its
    uncompressed size again -- the Python object overhead this project
    has measured twice, at 160 bytes an arc in the graph probe and a
    gigabyte in the determinisation reader.
    """

    def test_it_reads_plain_text(self, corpus):
        assert list(stream_sentences(corpus)) == SENTENCES

    def test_it_reads_gzip(self, gzipped):
        assert list(stream_sentences(gzipped)) == SENTENCES

    def test_it_is_a_generator_rather_than_a_list(self, corpus):
        """
        The property that matters at 1,437MiB, and the only cheap way to
        assert it: a generator has not read anything until it is asked.
        """
        stream = stream_sentences(corpus)
        assert hasattr(stream, "__next__")
        assert next(stream) == SENTENCES[0]

    def test_the_limit_stops_early(self, corpus):
        assert list(stream_sentences(corpus, limit=2)) == SENTENCES[:2]

    def test_the_limit_counts_lines_rather_than_reading_them_all(
        self, tmp_path, monkeypatch
    ):
        """
        **`--sentences 1000` on a 40-million-line corpus must read 1,000
        lines, not 40 million.** A limit applied after the read is a
        limit on the output and not on the work, which is the difference
        between a laptop run and no laptop run.

        `raising=False` because the module has no `open` of its own --
        it resolves the builtin -- so the patch adds a module global that
        shadows it, and monkeypatch removes it again. The first version
        tried to save the attribute first and failed on its absence.
        """
        path = tmp_path / "big.txt"
        path.write_text("".join(f"LINE {n}\n" for n in range(10000)), encoding="utf-8")
        read = []
        import BenNevis.run.train_lm as module

        real_open = open

        class Counting:
            def __init__(self, handle):
                self.handle = handle

            def __iter__(self):
                for line in self.handle:
                    read.append(line)
                    yield line

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return self.handle.__exit__(*_)

        monkeypatch.setattr(
            module,
            "open",
            lambda *a, **k: Counting(real_open(*a, **k)),
            raising=False,
        )
        taken = list(stream_sentences(path, limit=5))
        assert len(taken) == 5
        assert len(read) <= 6, f"read {len(read)} lines to yield 5"

    def test_blank_lines_are_skipped(self, tmp_path):
        path = tmp_path / "gaps.txt"
        path.write_text("ONE\n\n  \nTWO\n", encoding="utf-8")
        assert list(stream_sentences(path)) == ["ONE", "TWO"]


@pytest.mark.torch
class TestTheBatching:
    """
    Marked, because `batches` pads into tensors and so needs torch --
    tier 1 installs pytest and pyyaml alone. The streaming and argument
    tests above deliberately stay in tier 1, where they belong: they
    need neither.

    **This is the third module this session to reach for torch from an
    unmarked test**, after both profiling probes, and the suite was green
    on a developer machine every time. Running tier 1 with the heavy
    wheels unimportable is the only check that sees it.
    """

    def test_every_sentence_appears_exactly_once(self):
        sequences = [[1, 2, 3], [1, 2], [1, 2, 3, 4], [1, 5]]
        seen = []
        for tokens, lengths in batches(sequences, 2, padding=0):
            for row, length in zip(tokens.tolist(), lengths.tolist()):
                seen.append(row[:length])
        assert sorted(seen) == sorted(sequences)

    def test_the_length_is_the_real_length_not_the_padded_width(self):
        """
        **The assertion the model's correctness rests on.** `lengths` is
        what excludes the padding from the loss; a width passed here
        trains on invented tokens and simply produces a worse model.
        """
        sequences = [[1, 2], [1, 2, 3, 4, 5]]
        for tokens, lengths in batches(sequences, 2, padding=0, shuffle=False):
            assert tokens.shape[1] == 5
            assert sorted(lengths.tolist()) == [2, 5]

    def test_it_pads_with_what_it_was_given(self):
        sequences = [[1, 2], [1, 2, 3]]
        for tokens, _ in batches(sequences, 2, padding=7, shuffle=False):
            assert tokens[0].tolist()[-1] == 7 or tokens[1].tolist()[-1] == 7

    def test_sentences_are_grouped_by_length(self):
        """
        Not cosmetic: LM sentences differ in length by an order of
        magnitude, so an ungrouped batch of sixty-four pays for its
        longest member sixty-four times.
        """
        sequences = [[1] * n for n in (2, 40, 3, 41, 4, 42)]
        widths = [int(tokens.shape[1]) for tokens, _ in batches(sequences, 3, 0)]
        assert sorted(widths) == [4, 42], (
            f"widths {widths}: a grouped split gives one narrow batch and "
            f"one wide one, an ungrouped split gives two wide ones"
        )

    def test_an_ungrouped_split_would_be_wider(self):
        """
        The counter-example, so the test above is known to discriminate
        rather than merely to pass -- the shape `split_entries`'
        balance test needed.
        """
        sequences = [[1] * n for n in (2, 40, 3, 41, 4, 42)]
        ungrouped = [
            max(len(row) for row in sequences[start : start + 3])
            for start in range(0, 6, 3)
        ]
        assert ungrouped == [40, 42], "both batches wide, which is what grouping avoids"

    def test_the_batch_order_is_shuffled(self):
        """
        Grouping by length must not also order the *training*: a model
        shown every short sentence first and every long one last has been
        given a curriculum nobody chose.
        """
        sequences = [[1] * n for n in range(2, 40)]
        orders = []
        for seed in (0, 1):
            orders.append(
                [
                    int(tokens.shape[1])
                    for tokens, _ in batches(sequences, 2, 0, seed=seed)
                ]
            )
        assert orders[0] != sorted(orders[0]), "the batches came out in length order"
        assert orders[0] != orders[1], "the seed had no effect"


class TestTheArguments:
    def test_the_defaults_are_the_shape_a_run_needs(self):
        args = build_parser().parse_args(["--text", "t", "--out", "o"])
        assert args.merges == 5000
        assert args.n_state == 512
        assert args.n_ctx == 256
        assert args.sentences is None, "unset must mean the whole corpus"

    def test_the_text_and_the_output_are_required(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args([])

    def test_the_warmup_is_declared(self):
        """
        The acoustic lane's warmup was implemented, tested and
        unreachable from every recipe for months because no config
        declared the key. Here it is a flag with a default, so the
        equivalent failure is simply not available -- which is worth one
        assertion.
        """
        args = build_parser().parse_args(["--text", "t", "--out", "o"])
        assert args.warmup_steps == 500


@pytest.mark.torch
class TestARunProducesSomethingTheScorerCanLoad:
    """
    **The end-to-end gate, on 27,000 parameters.** It is not about the
    model: it is about the artefact. The checkpoint has to carry the
    tokeniser with the weights, because a piece's index is a row of the
    embedding -- pair a model with a tokeniser learned from a different
    sample and it reads one piece as another, silently, with a plausible
    perplexity.
    """

    def test_the_checkpoint_rebuilds_a_working_scorer(self, tmp_path):
        torch = pytest.importorskip("torch")
        from BenNevis.lm.neural import NeuralScorer, SubwordLanguageModel
        from BenNevis.lm.subword import BpeTokeniser
        from BenNevis.run.train_lm import main

        corpus = tmp_path / "lm.txt"
        corpus.write_text(
            "".join(f"{sentence}\n" for sentence in SENTENCES * 40), encoding="utf-8"
        )
        out = tmp_path / "exp" / "lm.pt"
        assert (
            main(
                [
                    "--text",
                    str(corpus),
                    "--out",
                    str(out),
                    "--merges",
                    "30",
                    "--n-state",
                    "32",
                    "--n-head",
                    "4",
                    "--n-layer",
                    "2",
                    "--n-ctx",
                    "48",
                    "--batch-size",
                    "4",
                    "--max-steps",
                    "5",
                    "--log-every",
                    "5",
                    "--device",
                    "cpu",
                ]
            )
            == 0
        )
        assert out.is_file()

        saved = torch.load(out, map_location="cpu", weights_only=False)
        assert set(saved) >= {"MODEL_STATE", "SHAPE", "TOKENISER", "STEPS"}
        assert saved["STEPS"] == 5

        # Rebuild exactly as a decode would, from the checkpoint alone.
        tokeniser = BpeTokeniser(
            [tuple(pair) for pair in saved["TOKENISER"]["merges"]],
            alphabet=set(saved["TOKENISER"]["alphabet"]),
        )
        model = SubwordLanguageModel(**saved["SHAPE"])
        model.load_state_dict(saved["MODEL_STATE"])
        scorer = NeuralScorer(model=model, tokeniser=tokeniser)
        scorer.prepare([("THE", "CAT")])
        assert scorer.weight(["THE", "CAT"]) > 0

    def test_a_missing_corpus_is_an_error_rather_than_an_empty_model(self, tmp_path):
        from BenNevis.run.train_lm import main

        assert (
            main(
                [
                    "--text",
                    str(tmp_path / "absent.txt"),
                    "--out",
                    str(tmp_path / "o.pt"),
                ]
            )
            == 1
        )
        assert not (tmp_path / "o.pt").exists()
