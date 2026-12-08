import os
from pathlib import Path

import openpyxl
import pytest

from ytds.config import REPO_ROOT
from ytds.pipeline.sheet import HEADERS, SheetError, dedupe_key, is_cut, normalize_line, parse_sheet

C, S = HEADERS["customer"], HEADERS["seller"]


@pytest.mark.parametrize("src,want", [
    ("CityPack একটু compact.", "CityPack একটু compact।"),
    ("৬.৫ ফুট", "৬.৫ ফুট।"),
    ("Bashundhara R/A-তে থাকি", "Bashundhara R/A-তে থাকি।"),
    ("আছে?", "আছে?"),
    ("  দুই   চুলা।  ", "দুই চুলা।"),
    ("জি, COD available. চাইলে bKash-এও দিতে পারেন।", "জি, COD available। চাইলে bKash-এও দিতে পারেন।"),
])
def test_normalize_line(src, want):
    assert normalize_line(src) == want


def test_is_cut_and_dedupe_key():
    assert is_cut("ঠিক আছে" + chr(0xFFFD))
    assert not is_cut("ঠিক আছে")
    assert dedupe_key("CityPack  আছে.") == dedupe_key("citypack আছে।")


def _book(path, sheets):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for title, rows in sheets.items():
        ws = wb.create_sheet(title)
        for r in rows:
            ws.append(r)
    wb.save(path)
    return path


def test_parse_sheet_seller_and_customer(tmp_path):
    p = _book(tmp_path / "a.xlsx", {
        "c1": [[C, S], ["c-a", "s-a"], ["c-b", "s-b"], ["c-c", "s-c"]],
        "c2": [[C, S], ["d-a", "t-a"], ["d-b", "t-b"], ["d-c", "t-c"]],
    })
    sel = parse_sheet(p, "seller")
    assert [(r["conv"], r["turn"], r["text_src"], r["context_prev"], r["gen_state"]) for r in sel] == [
        ("c1", 1, "s-a।", "c-a", "pending"), ("c1", 2, "s-b।", "c-b", "pending"), ("c1", 3, "s-c।", "c-c", "pending"),
        ("c2", 1, "t-a।", "d-a", "pending"), ("c2", 2, "t-b।", "d-b", "pending"), ("c2", 3, "t-c।", "d-c", "pending"),
    ]
    cus = parse_sheet(p, "customer")
    assert [(r["conv"], r["turn"], r["text_src"], r["context_prev"]) for r in cus][:4] == [
        ("c1", 1, "c-a।", None), ("c1", 2, "c-b।", "s-a"), ("c1", 3, "c-c।", "s-b"), ("c2", 1, "d-a।", None),
    ]


def test_parse_sheet_marks_cut_lines(tmp_path):
    p = _book(tmp_path / "a.xlsx", {"c1": [[C, S], ["q", "ঠিক" + chr(0xFFFD)], ["q", "ভালো"]]})
    assert [r["gen_state"] for r in parse_sheet(p, "seller")] == ["skipped_cut", "pending"]


def test_parse_sheet_tolerates_hand_made_sheets(tmp_path):
    p = _book(tmp_path / "a.xlsx", {
        "padded": [[C + " ", " " + S, "source"], ["q1", "a1", "x"], ["q2", None, "x"], [None, "a3", "x"], ["q4", "  ", None]],
        "empty": [],
        "header_only": [[C, S]],
    })
    rows = parse_sheet(p, "seller")
    assert [(r["conv"], r["turn"], r["text_src"], r["context_prev"]) for r in rows] == [
        ("padded", 1, "a1।", "q1"), ("padded", 3, "a3।", None),
    ]
    cus = parse_sheet(p, "customer")
    assert [(r["turn"], r["context_prev"]) for r in cus] == [(1, None), (2, "a1"), (4, "a3")]


def test_parse_sheet_without_headers_names_the_sheet(tmp_path):
    p = _book(tmp_path / "a.xlsx", {"ok": [[C, S], ["q", "a"]], "bad_one": [["foo", "bar"], ["q", "a"]]})
    with pytest.raises(SheetError, match="bad_one"):
        parse_sheet(p, "seller")


def test_parse_sheet_rejects_unknown_side(tmp_path):
    p = _book(tmp_path / "a.xlsx", {"ok": [[C, S], ["q", "a"]]})
    with pytest.raises(ValueError):
        parse_sheet(p, "both")


SHEETS_DIR = Path(os.environ.get("YTDS_TEST_SHEETS") or REPO_ROOT / "TTS-elevenlabs-data")


@pytest.mark.parametrize("name,convs,nrows,nchars", [
    ("lina_prosody_from_conversations_17k.xlsx", 12, 282, 16984),
    ("lina_prosody_written_9k.xlsx", 9, 280, 8876),
])
def test_parse_real_sheets(name, convs, nrows, nchars):
    path = SHEETS_DIR / name
    if not path.exists():
        pytest.skip(f"{path} not present")
    rows = parse_sheet(path, "seller")
    assert len({r["conv"] for r in rows}) == convs
    assert len(rows) == nrows
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    raw = 0
    for ws in wb.worksheets:
        it = ws.iter_rows(values_only=True)
        head = [str(c).strip() if c is not None else "" for c in next(it)]
        col = head.index(S)
        raw += sum(len(str(r[col]).strip()) for r in it if r[col] is not None and str(r[col]).strip())
    wb.close()
    assert raw == nchars
