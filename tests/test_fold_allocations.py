"""The fold makes what a choice, a tool call or a content block needs once, not for each token."""

from __future__ import annotations

from reef_client import stream_fold
from reef_client.stream_fold import StreamFold


def test_a_choice_is_made_once_for_all_its_tokens(monkeypatch) -> None:
    """``setdefault`` built a new choice, with its ``ReasoningDetails``, for every chunk and dropped it again."""
    made: list[object] = []

    class Counted(stream_fold.ReasoningDetails):
        def __init__(self, *args: object) -> None:
            made.append(self)
            super().__init__(*args)

    monkeypatch.setattr(stream_fold, "ReasoningDetails", Counted)
    fold = StreamFold()
    for token in range(500):
        call = {"index": 0, "id": "t" if token == 0 else None, "function": {"arguments": f"{token},"}}
        for index in (0, 1):
            fold.add(
                {"id": "c", "choices": [{"index": index, "delta": {"content": f"{token} ", "tool_calls": [call]}}]}
            )
    assert len(made) == 2
    response = fold.response
    assert response is not None and [choice["index"] for choice in response["choices"]] == [0, 1]
    message = response["choices"][1]["message"]
    assert message["content"] == "".join(f"{token} " for token in range(500))
    assert message["tool_calls"] == [
        {"id": "t", "type": "function", "function": {"name": "", "arguments": "".join(f"{t}," for t in range(500))}}
    ]


def test_a_content_block_keeps_its_type_whatever_the_later_deltas_say() -> None:
    fold = StreamFold()
    fold.add({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "a"}})
    fold.add({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "b"}})
    fold.add(
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t", "input": {}}}
    )
    fold.add({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}})
    response = fold.response
    assert response is not None
    assert response["content"] == [
        {"type": "thinking", "thinking": "a", "text": "b"},
        {"type": "tool_use", "id": "t", "input": {}},
    ]
