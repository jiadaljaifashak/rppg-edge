"""README blocks are filled from the results and fail loudly when a marker is missing."""

from __future__ import annotations

import pytest

from eval.report import fill


def test_fill_replaces_only_the_named_block_and_is_repeatable():
    text = "a\n<!-- x:start -->\nold 1\nold 2\n<!-- x:end -->\nb"
    once = fill(text, {"x": r"new \1 5 %"})
    assert once == "a\n<!-- x:start -->\nnew \\1 5 %\n<!-- x:end -->\nb"
    assert fill(once, {"x": r"new \1 5 %"}) == once


def test_fill_missing_marker():
    with pytest.raises(RuntimeError):
        fill("no markers", {"x": "y"})
