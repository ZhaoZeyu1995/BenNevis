#!/usr/bin/env python3
"""
What `determinize_star` costs, and what it saves, at real vocabularies.

`BenNevis.decode.determinize` is verified on transducers small enough to
enumerate. This asks the question that decides whether it can replace the
stage Kaldi does: **on the real lexicon and the real 3-gram, does it
shrink the graph, and does it fit?**

It is a measurement rather than a test, so it lives here and not in
`tests/`, and it is dispatched rather than scheduled. `compose_lg`'s
docstring records what `k2.determinize` costs at the same sizes, which is
the comparison:

====== ================ ============== ======= ========
 words   our cleaned LG   k2 determinize  ratio     time
====== ================ ============== ======= ========
 2,000           22,533         29,186   1.30x     0.2s
 8,000           99,944        215,236   2.15x     4.0s
32,000          411,927      1,225,123   2.97x    70.8s
====== ================ ============== ======= ========

**Those figures do not say which words were chosen, so they are not
reproducible**, which is a gap in the record rather than in the result.
This writes the rule down: the `--words` most probable unigrams of the
model that the lexicon can also pronounce, excluding the sentence
boundaries. It prints its own baseline column beside the determinised one
so the ratio stands on its own whatever the historical selection was.

What it measures, per vocabulary size
-------------------------------------
**The baseline** is `compose_lg`: compose, connect, strip the
disambiguation symbols, remove epsilons. That is the graph the decoder
loads today.

**Kaldi's order, in Python** is compose, `determinize_star` with the
symbols *retained*, then strip and remove epsilons, then `minimise`. The
symbols must still be on the graph when it is determinised -- they are
what makes it functional -- which is why `compose_lg`'s stripping cannot
simply be moved.

Both semirings are measured and they answer different questions. With
`--use-log=true`, Kaldi's own setting, paths sharing an input string are
log-added, so **the weights change by design** and only the size is
comparable. With the tropical semiring the weights do not change, so the
graph can be checked against the baseline as a function -- which is what
`--verify` does, on phone sequences drawn from the restricted lexicon.

Usage
-----
    python3 tools/graph/determinize_probe.py \\
        --lexicon corpus/librispeech-lexicon.txt \\
        --arpa data/local/lm/lm_tgsmall.arpa.gz \\
        --words 2000 8000 32000 \\
        --out artefacts/determinize.json

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def peak_mib() -> float:
    """
    This process's peak resident size, in MiB.

    `ru_maxrss` is kilobytes on Linux and bytes on macOS, and the probe is
    read on Linux runners, so the Linux unit is assumed and the platform
    is named in the output rather than guessed at.
    """
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / 2**20
    return usage / 2**10


def most_probable_words(model, pronounceable: Set[str], count: int) -> List[str]:
    """
    The `count` most probable unigrams the lexicon can pronounce.

    Sorted by probability and then by the word, so the selection is a
    function of the inputs alone -- the thing the historical table did
    not record. The sentence boundaries are excluded because they are not
    lexicon entries; `prepare_lang` reserves them itself.

    Arguments
    ---------
    model: ArpaModel
        The full model.
    pronounceable: Set[str]
        The words the lexicon has an entry for.
    count: int
        How many to take.

    Returns
    -------
    List[str]
        The chosen words, sorted.
    """
    unigrams = [
        (entry.logprob, word)
        for key, entry in model.entries.items()
        if len(key) == 1
        for word in (key[0],)
        if word in pronounceable and word not in ("<s>", "</s>")
    ]
    unigrams.sort(key=lambda pair: (-pair[0], pair[1]))
    return sorted(word for _logprob, word in unigrams[:count])


def restrict_model(model, words: Set[str]):
    """
    The model with every n-gram mentioning a word outside `words` dropped.

    The sentence boundaries survive, because an n-gram model without them
    scores no sentence at all.
    """
    from BenNevis.lm.arpa import ArpaModel

    keep = words | {"<s>", "</s>"}
    entries = {
        key: entry
        for key, entry in model.entries.items()
        if all(word in keep for word in key)
    }
    counts: Dict[int, int] = {}
    for key in entries:
        counts[len(key)] = counts.get(len(key), 0) + 1
    return ArpaModel(entries=entries, counts=counts)


def pronunciations(entries) -> Dict[str, List[Tuple[str, ...]]]:
    """
    `read_lexicon`'s list of `(word, phones)` pairs, keyed by word.

    It returns a **list** rather than a mapping, because a word may have
    several pronunciations and the file's order decides `L.fst`'s state
    numbering. Keying it is safe here only because this probe builds its
    own dictionary and never compares bytes with Kaldi's.
    """
    out: Dict[str, List[Tuple[str, ...]]] = {}
    for word, phones in entries:
        out.setdefault(word, []).append(tuple(phones))
    return out


def write_dictionary(
    out_dir: Path, lexicon: Dict[str, List[Tuple[str, ...]]], words: Sequence[str]
) -> Path:
    """
    A dictionary directory holding only `words`, for `prepare_lang`.

    The real `prepare_lang` is run rather than the symbol tables being
    made up here, so the integers the graph is built against come from
    the same code the recipe uses.
    """
    dict_dir = out_dir / "dict"
    dict_dir.mkdir(parents=True, exist_ok=True)
    silence = ["SIL", "SPN"]
    used: Set[str] = set()
    lines = []
    for word in words:
        for pronunciation in lexicon[word]:
            used.update(pronunciation)
            lines.append(" ".join([word] + list(pronunciation)))
    # `<UNK>` is the out-of-vocabulary word and must be pronounceable, or
    # `prepare_lang` has nothing to map an unknown word to.
    if "<UNK>" not in words:
        lines.append("<UNK> SPN")
    (dict_dir / "lexicon.txt").write_text("\n".join(sorted(lines)) + "\n")
    (dict_dir / "silence_phones.txt").write_text("\n".join(silence) + "\n")
    (dict_dir / "optional_silence.txt").write_text("SIL\n")
    # Grouped the way LibriSpeech's own dictionary groups them: a phone
    # with its stress variants on one line, which decides `phones.txt`'s
    # numbering and so every integer in every artefact.
    groups: Dict[str, List[str]] = {}
    for phone in sorted(used - set(silence)):
        base = phone.rstrip("0123456789")
        groups.setdefault(base, []).append(phone)
    (dict_dir / "nonsilence_phones.txt").write_text(
        "\n".join(" ".join(sorted(members)) + " " for members in groups.values())
        + "\n"
    )
    (dict_dir / "extra_questions.txt").write_text("")
    return dict_dir


def build_lg(lang_dir: Path, dict_dir: Path, model, sil_prob: float, pdp: bool):
    """
    `L_disambig o G`, composed and connected, symbols still on it.

    This is the graph Kaldi hands `fstdeterminizestar`, and the reason it
    is returned before `compose_lg`'s stripping is that the symbols are
    what make it determinisable: stripping first turned 22,533 arcs into
    444,789 when that was measured, a 19.7x blow-up, which is exactly
    what they exist to prevent.
    """
    import k2

    from BenNevis.decode.graph import load_openfst_text
    from BenNevis.lm import build_fst_text
    from BenNevis.lm.lexicon import build_disambig_fst_text, read_lexicon
    from BenNevis.decode.pipeline import read_symbol_table

    words = read_symbol_table(lang_dir / "words.txt")
    phones = read_symbol_table(lang_dir / "phones.txt")
    lexicon = read_lexicon(dict_dir / "lexicon.txt")
    # Keyword arguments throughout: the signature is
    # `(lexicon, words, phones)` and passing the last two the other way
    # round is a graph that is wrong rather than one that fails -- it
    # happened to fail here, loudly, which was luck.
    lexicon_text = build_disambig_fst_text(
        lexicon,
        words=words,
        phones=phones,
        sil_prob=sil_prob,
        position_dependent_phones=pdp,
    )
    grammar_text = build_fst_text(model, symbols=words)
    lexicon_fsa = load_openfst_text(lexicon_text)
    grammar_fsa = load_openfst_text(grammar_text)
    composed = k2.connect(k2.compose(k2.arc_sort(lexicon_fsa), grammar_fsa))
    first_disambig = min(
        (index for name, index in phones.items() if name.startswith("#")),
        default=len(phones),
    )
    return composed, first_disambig


def strip_and_clean(fsa, first_disambig: int):
    """
    What `compose_lg` does after composing: zero the disambiguation
    symbols and remove the epsilons they become.

    Stripping a determinised graph **reintroduces input epsilons**, which
    is why Kaldi runs `fstrmepslocal` here and why this reports the size
    before and after: the pre-strip figure is what determinisation
    achieved, and the post-strip one is what the decoder would load.
    """
    import k2
    import torch

    labels = fsa.labels.clone()
    labels[labels >= first_disambig] = 0
    fsa = fsa.clone()
    fsa.labels = labels
    return k2.connect(k2.remove_epsilon(k2.arc_sort(fsa)))


def shape(fsa) -> Dict[str, int]:
    """A graph's size, as the two numbers that matter to the decoder."""
    return {"states": int(fsa.shape[0]), "arcs": int(fsa.num_arcs)}


def verify(baseline, candidate, dict_dir: Path, lang_dir: Path, draws: int) -> Dict:
    """
    That the determinised graph is the same function as the baseline.

    Only meaningful in the **tropical** semiring: with `--use-log=true`
    the weights change by design, since paths sharing an input string are
    log-added rather than minimised, so there is nothing to be equal to.

    Phone sequences are drawn from the restricted lexicon rather than
    from the phone table, because a random phone string is rejected
    almost surely and a fingerprint of rejections compares nothing --
    the same reason `sample_lexicon_sequences` exists.
    """
    from BenNevis.decode.graph import LabelProbe
    from BenNevis.lm.lexicon import read_lexicon
    from BenNevis.decode.pipeline import read_symbol_table
    from BenNevis.utils.fingerprint import (
        position_dependent_table,
        sample_lexicon_sequences,
    )

    phones = read_symbol_table(lang_dir / "phones.txt")
    lexicon = read_lexicon(dict_dir / "lexicon.txt")
    # Position dependence is read off the phone table rather than
    # configured, so the suffixing cannot drift from the lexicon FST
    # being probed -- the reason `position_dependent_table` exists.
    names = sample_lexicon_sequences(
        lexicon,
        count=draws,
        seed=20261130,
        position_dependent_phones=position_dependent_table(phones),
    )
    # Each draw is `(words, phones)`; the probe reads the input side, so
    # the phones are what it is asked about.
    sequences = [
        [phones[name] for name in phone_names] for _words, phone_names in names
    ]
    left = LabelProbe(baseline)
    right = LabelProbe(candidate)
    compared = 0
    worst = 0.0
    mismatches: List[str] = []
    for sequence in sequences:
        a = left.weight(sequence)
        b = right.weight(sequence)
        if a is None and b is None:
            continue
        if a is None or b is None:
            mismatches.append(f"{sequence}: {a} against {b}")
            continue
        compared += 1
        worst = max(worst, abs(a - b))
    return {
        "compared": compared,
        "worst_gap": worst,
        "mismatches": mismatches[:5],
        "rejected_by_one_side": len(mismatches),
    }


def measure(
    lexicon_path: Path,
    arpa: Path,
    size: int,
    work: Path,
    sil_prob: float,
    pdp: bool,
    use_log: bool,
    draws: int,
    max_states: int,
) -> Dict:
    """One vocabulary size, both graphs, with times and peak memory."""
    from BenNevis.decode.determinize import (
        DeterminizationLimit,
        NotFunctionalError,
        determinize_star,
    )
    from BenNevis.decode.minimise import minimise
    from BenNevis.lm.arpa import read_arpa
    from BenNevis.lm.lexicon import read_lexicon
    from BenNevis.lm.prepare import prepare_lang

    full = read_arpa(arpa)
    entries = pronunciations(read_lexicon(lexicon_path))
    words = most_probable_words(full, set(entries), size)
    model = restrict_model(full, set(words))
    result: Dict = {
        "requested_words": size,
        "selected_words": len(words),
        "ngrams": len(model.entries),
        "use_log": use_log,
    }

    out = work / f"n{size}"
    dict_dir = write_dictionary(out, entries, words)
    lang_dir = out / "lang"
    prepare_lang(
        dict_dir,
        "<UNK>",
        lang_dir,
        position_dependent_phones=pdp,
        sil_prob=sil_prob,
        write_fsts=False,
        compile_fsts="false",
    )

    start = time.monotonic()
    composed, first_disambig = build_lg(lang_dir, dict_dir, model, sil_prob, pdp)
    result["compose_seconds"] = round(time.monotonic() - start, 3)
    result["composed"] = shape(composed)

    start = time.monotonic()
    baseline = strip_and_clean(composed, first_disambig)
    result["baseline_seconds"] = round(time.monotonic() - start, 3)
    result["baseline"] = shape(baseline)

    try:
        start = time.monotonic()
        determinised = determinize_star(
            composed, use_log=use_log, epsilon=0, max_states=max_states
        )
        result["determinize_seconds"] = round(time.monotonic() - start, 3)
        result["determinised"] = shape(determinised)
    except (DeterminizationLimit, NotFunctionalError) as error:
        result["determinize_error"] = f"{type(error).__name__}: {error}"
        result["peak_mib"] = round(peak_mib(), 1)
        return result

    start = time.monotonic()
    cleaned = strip_and_clean(determinised, first_disambig)
    result["determinised_cleaned_seconds"] = round(time.monotonic() - start, 3)
    result["determinised_cleaned"] = shape(cleaned)

    start = time.monotonic()
    compacted = minimise(cleaned)
    result["minimise_seconds"] = round(time.monotonic() - start, 3)
    result["minimised"] = shape(compacted)

    # The figure that decides everything: the graph the decoder would
    # load, against the graph it loads today.
    result["ratio_vs_baseline"] = round(
        result["minimised"]["arcs"] / max(result["baseline"]["arcs"], 1), 4
    )
    if not use_log:
        result["verified"] = verify(baseline, cleaned, dict_dir, lang_dir, draws)
    else:
        result["verified"] = {
            "skipped": "use_log changes the weights by design, so there is "
            "nothing for the baseline to be equal to"
        }
    result["peak_mib"] = round(peak_mib(), 1)
    return result


#: The table's header, printed before the first row rather than after
#: the last, so a killed job still leaves something readable.
HEADER = (
    f"{'words':>8} {'semiring':>9} {'baseline':>10} {'determinised':>13} "
    f"{'cleaned':>10} {'minimised':>10} {'ratio':>7} {'seconds':>8} "
    f"{'peak MiB':>9}"
)


def format_row(row: Dict) -> str:
    """One measurement as a line of the table."""
    semiring = "log" if row.get("use_log") else "tropical"
    if "determinised" not in row:
        return (
            f"{row['requested_words']:>8} {semiring:>9} "
            f"{row.get('baseline', {}).get('arcs', 0):>10} "
            f"{row.get('determinize_error', 'failed'):>13}"
        )
    return (
        f"{row['requested_words']:>8} {semiring:>9} "
        f"{row['baseline']['arcs']:>10} "
        f"{row['determinised']['arcs']:>13} "
        f"{row['determinised_cleaned']['arcs']:>10} "
        f"{row['minimised']['arcs']:>10} "
        f"{row['ratio_vs_baseline']:>7} "
        f"{row['determinize_seconds']:>8} "
        f"{row['peak_mib']:>9}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--lexicon", type=Path, required=True)
    parser.add_argument("--arpa", type=Path, required=True)
    parser.add_argument(
        "--words",
        type=int,
        nargs="+",
        default=[2000, 8000, 32000],
        help="vocabulary sizes, which are the sizes compose_lg's table "
        "records k2.determinize's growth at",
    )
    parser.add_argument("--sil-prob", type=float, default=0.5)
    parser.add_argument(
        "--position-dependent-phones", action="store_true", default=True
    )
    parser.add_argument(
        "--semirings",
        nargs="+",
        default=["tropical", "log"],
        choices=["tropical", "log"],
        help="log is Kaldi's own setting and the one that decides the "
        "size; tropical is the one whose weights can be verified against "
        "the baseline",
    )
    parser.add_argument(
        "--draws", type=int, default=24, help="sequences for --semirings tropical"
    )
    parser.add_argument("--max-states", type=int, default=20_000_000)
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    import tempfile

    work = args.work
    temporary = None
    if work is None:
        temporary = tempfile.TemporaryDirectory()
        work = Path(temporary.name)
    work.mkdir(parents=True, exist_ok=True)

    results: List[Dict] = []
    # **Each row is printed and written as it finishes**, not at the end.
    # The largest size is the one that may not fit, and a job killed at
    # its ceiling or by the kernel would otherwise take every row with
    # it -- which this project has lost three measurements to already.
    print(HEADER, flush=True)
    for name in args.semirings:
        for size in sorted(args.words):
            logging.info("measuring %d words in the %s semiring", size, name)
            try:
                row = measure(
                    args.lexicon,
                    args.arpa,
                    size,
                    work,
                    args.sil_prob,
                    args.position_dependent_phones,
                    name == "log",
                    args.draws,
                    args.max_states,
                )
            except MemoryError:
                # Said rather than crashed on, because running out is one
                # of the two answers this probe exists to get.
                row = {
                    "requested_words": size,
                    "use_log": name == "log",
                    "determinize_error": "MemoryError",
                    "peak_mib": round(peak_mib(), 1),
                }
            results.append(row)
            print(format_row(row), flush=True)
            verified = row.get("verified", {})
            if "compared" in verified:
                print(
                    f"         verified on {verified['compared']} sequences, "
                    f"worst gap {verified['worst_gap']:.3g}, "
                    f"{verified['rejected_by_one_side']} one-sided",
                    flush=True,
                )
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(results, indent=2) + "\n")
            if "determinize_error" in row:
                # A size that did not fit says nothing good about the
                # next one up, and the next one up is dearer.
                logging.warning(
                    "%d words did not complete, so the larger sizes are "
                    "not attempted in this semiring",
                    size,
                )
                break

    if temporary is not None:
        temporary.cleanup()

    # A probe that measured nothing must not report success: the same
    # rule the graph gate learned from `compared == 0`.
    if not any("determinised" in row for row in results):
        logging.error("nothing was determinised, so nothing was measured")
        return 1
    failed = [row for row in results if "determinize_error" in row]
    if failed:
        logging.warning(
            "%d of %d measurements did not complete; see the table",
            len(failed),
            len(results),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
