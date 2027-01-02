"""The merge of an edit that started from a text which no artifact holds, so that Reef cannot merge it itself."""

from __future__ import annotations

from difflib import SequenceMatcher


class MergeConflictError(Exception):
    """Both sides changed the same lines of a file, or one removed the file that the other changed."""


def merge_texts(base: str | None, theirs: str | None, mine: str | None) -> str | None:
    """``mine`` put on ``theirs``, as both changed ``base``; ``None`` is a file that is not there. MergeConflictError when
    both changed it in ways that do not go together."""
    if mine in (base, theirs):
        return theirs
    if theirs == base:
        return mine
    if base is None or theirs is None or mine is None:
        raise MergeConflictError
    return merge_lines(base, theirs, mine)


def merge_lines(base: str, theirs: str, mine: str) -> str:
    """The lines that ``theirs`` and ``mine`` changed in ``base``, put together as Reef does (``merge_lines`` of its
    ``reef.harness.sync``).

    Each side's changes are runs of ``base`` lines that it replaced, possibly none (an insertion). Runs that share a
    line, or insertions at one place, form a group. A group that one side made alone applies, so does one that both
    made alike, and two different insertions at one place keep both, theirs first; any other group is a conflict.
    """
    lines = base.splitlines(keepends=True)
    edits: list[tuple[int, int, int, list[str]]] = []
    for side, text in enumerate((theirs, mine)):
        other = text.splitlines(keepends=True)
        for tag, start, end, low, high in SequenceMatcher(None, lines, other, autojunk=False).get_opcodes():
            if tag != "equal":
                edits.append((start, end, side, other[low:high]))
    edits.sort(key=lambda edit: edit[:3])
    merged: list[str] = []
    cursor = 0
    while edits:
        group = [edits.pop(0)]
        first, stop = group[0][:2], group[0][1]
        while edits and (edits[0][0] < stop or edits[0][:2] == first == (stop, stop)):
            group.append(edits.pop(0))
            stop = max(stop, group[-1][1])
        sides = [[(start, end, text) for start, end, side, text in group if side == which] for which in (0, 1)]
        if sides[0] == sides[1]:
            sides.pop()
        elif all(sides) and any(start != end for start, end, _, _ in group):
            raise MergeConflictError
        for start, end, replacement in [*sides[0], *(sides[1] if len(sides) > 1 else [])]:
            merged.extend(lines[cursor:start])
            merged.extend(replacement)
            cursor = end
    merged.extend(lines[cursor:])
    return "".join(merged)


__all__ = [
    "MergeConflictError",
    "merge_lines",
    "merge_texts",
]
