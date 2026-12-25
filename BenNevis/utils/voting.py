"""
Combining several systems' transcripts by voting on each word.

This is NIST's ROVER (Fiscus, 1997) with one vote per system and no
confidences. The transcripts are aligned one after another into a row of
*slots*, each holding the word every system has there or nothing, and each
slot is then decided by majority. "Nothing" votes like a word, which is
how an insertion by one system is outvoted.

**It combines transcripts and not the networks' outputs because CTC
models cannot be averaged frame by frame.** Two trainings of one
configuration emit the same token on different frames 37% of the time, so
an average leaves blank the winner of every frame: five models averaging
27.27% came out at 48.43%, two thirds of it deletions. Voting needs no
common timing.

Functions
---------
align
    Add one transcript to the slots.
vote
    One utterance's combined transcript.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

from collections import Counter
from typing import List, Optional, Sequence

__all__ = ["align", "vote"]

#: `sclite`'s and ROVER's alignment costs. A substitution is dearer than
#: either gap and cheaper than both, so two different words share a slot
#: rather than taking one each.
SUBSTITUTION = 4
GAP = 3

Slot = List[Optional[str]]


def align(slots: Sequence[Slot], words: Sequence[str]) -> List[Slot]:
    """
    Add one system's transcript to the slots of those before it.

    Arguments
    ---------
    slots: Sequence[Slot]
        What the systems so far have, one entry a system in each slot and
        None where a system has no word.
    words: Sequence[str]
        The next system's transcript.

    Returns
    -------
    List[Slot]
        New slots, each one entry longer. A word costs nothing where any
        earlier system has it, and so does leaving out a slot that an
        earlier system also left out.
    """
    rows, columns = len(slots), len(words)
    systems = len(slots[0]) if slots else 0
    # Each cell is the cost so far and the step that reached it.
    match, leave, insert = range(3)
    table = [[(0, match)] * (columns + 1) for _ in range(rows + 1)]
    for row in range(rows + 1):
        for column in range(columns + 1):
            options = []
            if row and column:
                known = words[column - 1] in slots[row - 1]
                cost = table[row - 1][column - 1][0] + (0 if known else SUBSTITUTION)
                options.append((cost, match))
            if row:
                absent = None in slots[row - 1]
                cost = table[row - 1][column][0] + (0 if absent else GAP)
                options.append((cost, leave))
            if column:
                options.append((table[row][column - 1][0] + GAP, insert))
            if options:
                table[row][column] = min(options)

    aligned: List[Slot] = []
    row, column = rows, columns
    while row or column:
        step = table[row][column][1]
        if step == insert:
            column -= 1
            aligned.append([None] * systems + [words[column]])
        elif step == leave:
            row -= 1
            aligned.append([*slots[row], None])
        else:
            row, column = row - 1, column - 1
            aligned.append([*slots[row], words[column]])
    return aligned[::-1]


def vote(transcripts: Sequence[Sequence[str]]) -> List[str]:
    """
    The majority transcript of several systems.

    Arguments
    ---------
    transcripts: Sequence[Sequence[str]]
        One word sequence per system. **The order matters a little**: it
        is the order of alignment, and a tie goes to the earliest system
        among those tied.

    Returns
    -------
    List[str]
        The words that won their slots.

    Raises
    ------
    ValueError
        When there are no systems.
    """
    if not transcripts:
        raise ValueError("there are no transcripts to vote on")
    slots: List[Slot] = [[word] for word in transcripts[0]]
    for number, words in enumerate(transcripts[1:], start=1):
        if slots:
            slots = align(slots, words)
        else:
            # Every system so far said nothing, which `align` cannot count.
            slots = [[None] * number + [word] for word in words]
    winners = []
    for slot in slots:
        votes = Counter(slot)
        most = max(votes.values())
        winners.append(next(word for word in slot if votes[word] == most))
    return [word for word in winners if word is not None]
