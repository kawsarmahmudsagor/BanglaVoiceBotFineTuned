from pathlib import Path

import openpyxl
import pytest

from sellerds.model import Conversation
from sellerds.source import read_conversation
from sellerds.split import assign_splits, head_words


def _xlsx(path: Path, rows):
    wb = openpyxl.Workbook()
    ws = wb.active
    for r in rows:
        ws.append(r)
    wb.save(path)


def test_read_conversation_skips_empty_rows(tmp_path):
    p = tmp_path / "012_Pressure_Cooker.xlsx"
    _xlsx(p, [["ক্রেতা", "বিক্রেতা"], ["q1", "a1"], [None, None], ["q2", "a2"], ["", "x"]])
    c = read_conversation(p)
    assert c.id == "012_Pressure_Cooker" and c.product == "Pressure Cooker"
    assert [(t.buyer, t.seller) for t in c.turns] == [("q1", "a1"), ("q2", "a2")]


def test_read_conversation_rejects_wrong_header(tmp_path):
    p = tmp_path / "x.xlsx"
    _xlsx(p, [["buyer", "seller"], ["q", "a"]])
    with pytest.raises(ValueError):
        read_conversation(p)


def test_head_words_ignore_generic_and_sizes():
    assert head_words("Pressure Cooker 3L") == {"pressure", "cooker"}
    assert head_words("Mens Winter Jacket") == {"winter", "jacket"}


def test_splits_keep_near_duplicates_together():
    convs = [Conversation(f"{i:03d}_P{i}", f"Thing{i} Widget{i}", []) for i in range(100)]
    convs += [Conversation("200_Pressure_Cooker", "Pressure Cooker", []),
              Conversation("201_Pressure_Cooker_3L", "Pressure Cooker 3L", []),
              Conversation("202_Rice_Cooker", "Rice Cooker", [])]
    s = assign_splits(convs, seed=1, n_test=10, n_val=5)
    assert s["200_Pressure_Cooker"] == s["201_Pressure_Cooker_3L"]
    counts = {k: list(s.values()).count(k) for k in ("test", "val", "train")}
    assert 10 <= counts["test"] <= 11 and 5 <= counts["val"] <= 6 and sum(counts.values()) == 103
    assert assign_splits(convs, seed=1, n_test=10, n_val=5) == s  # deterministic
