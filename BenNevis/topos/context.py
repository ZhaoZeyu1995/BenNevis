"""
Topologies whose tokens depend on the phone before.

A topology's hub is what follows every phone, whichever it was. Here there is
one hub for each class of left phone instead, so an arc that enters a phone
knows what came before it and can carry a token of that pair, a biphone. What
comes out is still one FST from tokens to phones, so the numerator, the
denominator and the decoding graph are composed with it exactly as before.

Pairs are too many for the data to train a token each, so they are tied:

- A left context is a phone without its stress and word position.
- A phone keeps its stress, unless that variant of it is rare. It keeps its
  word position as well where `keep_position` asks for it.
- A pair seen `min_count` times has a unit of its own. The others share one
  unit for their phone.
- A silence phone has one unit, whatever is before it.

Kaldi's flat-start chain recipe has no alignments to grow a tree from either,
and its `prepare_e2e.sh --type biphone --tie true` also ties by count.

Standard library only.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2027
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from BenNevis.topos.build import build_openfst_int_text, is_disambig
from BenNevis.topos.spec import BLANK, EPS, FINALS_HUB, TopologySpec

#: The file in a language directory's `k2` that says its tokens are tied
#: biphones. A directory without one has a token set per phone.
CONTEXT_FILE = "context.json"


@dataclass(frozen=True)
class Context:
    """
    Which unit each phone is after each left context.

    Attributes
    ----------
    start: str
        The left context of an utterance's first phone.
    classes: Dict[str, str]
        A phone to the left context it is for the next one.
    units: Dict[str, Dict[str, str]]
        Left context, then phone, to unit.
    """

    start: str
    classes: Dict[str, str]
    units: Dict[str, Dict[str, str]]

    def names(self) -> List[str]:
        """Every unit, once, in an order that depends on nothing else."""
        return sorted({unit for row in self.units.values() for unit in row.values()})

    def write(self, path: Path) -> None:
        """Write the context as JSON."""
        path.write_text(json.dumps(asdict(self), indent=0) + "\n", encoding="utf-8")


def load_context(k2_dir: Path) -> Optional[Context]:
    """The context a language directory's `k2` was prepared with, if any."""
    path = Path(k2_dir) / CONTEXT_FILE
    if not path.is_file():
        return None
    return Context(**json.loads(path.read_text(encoding="utf-8")))


def tie(
    counts: Mapping[Tuple[str, ...], Mapping[str, float]],
    phones: Sequence[str],
    silence: Collection[str],
    min_count: float,
    position_dependent: bool,
    sil_phone: str,
    keep_position: bool = False,
) -> Context:
    """
    Tie the biphones by how often they occur.

    Arguments
    ---------
    counts: Mapping[Tuple[str, ...], Mapping[str, float]]
        Bigram counts from `BenNevis.lm.phone.expected_counts` at order 2.
    phones: Sequence[str]
        The phones, without `<eps>` or the disambiguation symbols.
    silence: Collection[str]
        The phones that take one unit in every context.
    min_count: float
        How often a pair must occur to have a unit of its own.
    position_dependent: bool
        Whether the phones carry `_B`, `_I`, `_E` and `_S`.
    sil_phone: str
        The phone an utterance is taken to start after.
    keep_position: bool
        Whether a phone's units differ by its position in the word. A rare
        stress then joins a commoner one in the same position, and a position
        that is rare in every stress joins its phone's commonest variant.

    Returns
    -------
    Context
    """
    if min_count <= 0:
        raise ValueError(f"min_count must be positive, not {min_count}")

    def split(phone: str) -> Tuple[str, str]:
        found = re.fullmatch("(.+)_([BIES])", phone) if position_dependent else None
        return (found[1], found[2]) if found else (phone, "")

    def variant(phone: str) -> str:
        return phone if keep_position else split(phone)[0]

    def left(phone: str) -> str:
        return re.sub(r"(?<=\D)\d$", "", split(phone)[0])

    start = left(sil_phone)
    seen: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for history, nexts in counts.items():
        before = left(history[-1]) if history[-1] in phones else start
        for phone, count in nexts.items():
            if phone in phones:
                seen[variant(phone)][before] += count

    # A rare variant joins its phone's commonest one, in its own position if
    # the variants there are common enough together.
    variants: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for name in sorted({variant(phone) for phone in phones}):
        variants[left(name)][split(name)[1]].append(name)
    total = {
        name: sum(seen[name].values())
        for group in variants.values()
        for names in group.values()
        for name in names
    }
    joined = {}
    for group in variants.values():
        commonest = max(sum(group.values(), []), key=total.__getitem__)
        for names in group.values():
            target = max(names, key=total.__getitem__)
            if sum(total[name] for name in names) < min_count:
                target = commonest
            for name in names:
                joined[name] = target if total[name] < min_count else name
    pooled: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for name, target in joined.items():
        for before, count in seen[name].items():
            pooled[target][before] += count

    silent = {variant(phone) for phone in silence}
    own = set()
    for name, row in pooled.items():
        if name in silent:
            continue
        # What is left must be enough to train the shared unit, which is also
        # what a pair that training never saw will be given.
        remaining = sum(row.values())
        for before, count in sorted(row.items(), key=lambda item: (-item[1], item[0])):
            if count < min_count or remaining - count < min_count:
                break
            own.add((before, name))
            remaining -= count

    def unit(before: str, phone: str) -> str:
        name = joined[variant(phone)]
        return f"{before}/{name}" if (before, name) in own else name

    classes = {phone: left(phone) for phone in phones}
    return Context(
        start=start,
        classes=classes,
        units={
            before: {phone: unit(before, phone) for phone in phones}
            for before in sorted(set(classes.values()))
        },
    )


def context_tokens(spec: TopologySpec, context: Context) -> List[str]:
    """The network's outputs: the blank, then each unit's tokens."""
    tokens = [BLANK] if spec.blank else []
    for unit in context.names():
        tokens.extend(spec.tokens_for_phone(unit))
    return tokens


def expand_with_context(
    spec: TopologySpec, variant_name: str, context: Context
) -> Tuple[List[Tuple[int, int, str, str]], List[int]]:
    """
    Expand a topology with one hub for each left context.

    The hub before the first phone is state 0. The states inside a phone are
    shared by every phone and context with the same unit, since a phone is
    only named by the arc that enters it.

    Arguments
    ---------
    spec: TopologySpec
        A topology whose phones are entered from the hub and left to it.
    variant_name: str
        Which variant, which must leave out the disambiguation symbols.
    context: Context
        From `tie`.

    Returns
    -------
    Tuple[List[Tuple[int, int, str, str]], List[int]]
        As `BenNevis.topos.build.expand` returns.
    """
    variant = spec.variant(variant_name)
    inside = [arc for arc in variant.arcs if arc.src is not None]
    if (
        variant.inter_phone_arcs
        or variant.finals != FINALS_HUB
        or any(arc.olabel != EPS for arc in inside)
        or any(arc.olabel == EPS for arc in variant.arcs if arc.src is None)
    ):
        raise ValueError(
            f"topology {spec.name!r} cannot take a phone context: its phones "
            f"must be entered from the hub, be named on entry and end there"
        )

    order = [context.start]
    order += [before for before in context.units if before != context.start]
    hubs = {before: state for state, before in enumerate(order)}
    blocks: Dict[Tuple[str, str], int] = {}
    arcs: List[Tuple[int, int, str, str]] = []
    if spec.blank:
        arcs.extend((hub, hub, BLANK, EPS) for hub in hubs.values())
    for before, hub in hubs.items():
        for phone, unit in context.units[before].items():
            after = hubs[context.classes[phone]]
            key = (unit, context.classes[phone])
            new = key not in blocks
            base = blocks.setdefault(key, len(hubs) + len(blocks) * variant.stride)
            for arc in variant.arcs:
                if arc.src is not None and not new:
                    continue
                arcs.append(
                    (
                        hub if arc.src is None else base + arc.src,
                        after if arc.dst is None else base + arc.dst,
                        arc.ilabel.format(phone=unit),
                        arc.olabel.format(phone=phone),
                    )
                )
    return arcs, sorted(hubs.values())


def build_k2_text(
    spec: TopologySpec,
    variant_name: str,
    phones: Sequence[str],
    *,
    isymbols: Dict[str, int],
    osymbols: Dict[str, int],
    context: Optional[Context] = None,
) -> str:
    """
    `build_openfst_int_text`, with a context where there is one.

    Arguments
    ---------
    spec, variant_name, phones, isymbols, osymbols
        As `build_openfst_int_text` takes them.
    context: Optional[Context]
        From `load_context`. None gives the topology without one.

    Returns
    -------
    str
        The FST in OpenFST's text format, with integer labels.
    """
    if context is None:
        return build_openfst_int_text(
            spec, variant_name, phones, isymbols=isymbols, osymbols=osymbols
        )
    wanted = {
        phone
        for phone in phones
        if phone not in spec.skip_phones and not is_disambig(phone)
    }
    if wanted != set(context.classes):
        raise ValueError(f"{CONTEXT_FILE} is for another phone table")
    arcs, finals = expand_with_context(spec, variant_name, context)
    lines = [f"{s} {d} {isymbols[i]} {osymbols[o]} 0.0" for s, d, i, o in arcs]
    lines.extend(str(state) for state in finals)
    return "\n".join(lines) + "\n"
