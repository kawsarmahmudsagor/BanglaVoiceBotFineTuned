import gzip
import json

import pytest

from app.core.prepare import PrepareError
from mlops_backend.prepare.cuts import build_cuts, clean_text, cut_record, group_name, head_cuts


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def test_clean_text_keeps_punctuation_and_drops_double_quotes():
    assert clean_text("সে  বলল, “রহিম’র বই–খাতা” কই?") == "সে বলল, রহিম'র বই-খাতা কই?"
    assert clean_text('"হ্যাঁ।"') == "হ্যাঁ।"   # the double quote is the end-of-utterance token
    assert clean_text("ক" + chr(0x93) + "খ" + chr(0x200B)) == "কখ"


def test_cut_record_resamples_only_other_rates():
    same = cut_record("a", "/x.flac", 16000, 16000, "ক", "bn")
    assert "transforms" not in same["recording"] and same["duration"] == 1.0
    other = cut_record("a", "/x.mp3", 32000, 65536, "ক", "bn")["recording"]
    assert (other["sampling_rate"], other["num_samples"], other["duration"]) == (16000, 32768, 2.048)
    assert other["transforms"][0]["kwargs"] == {"source_sampling_rate": 32000, "target_sampling_rate": 16000}


def rows(n, channel=None, text="আমি।"):
    return [{"sample_id": f"s{i}", "audio_path": f"/a/{i}.wav", "text": text, **({"channel": channel} if channel else {})}
            for i in range(n)]


def test_groups_shuffle_counts_and_skips(tmp_path):
    train = rows(30, "gen money") + rows(10, "plain") + rows(1, text="क")
    lengths = {"/a/3.wav": 31}
    build = build_cuts(lambda t: "क" if "क" in t else "", "bn", 1,
                       probe=lambda p: (16000, 16000 * lengths.get(str(p), 2), 1))
    res = build({"train": train, "val": rows(5)}, tmp_path)
    groups = json.loads((tmp_path / "groups.json").read_text(encoding="utf-8"))
    assert {g: v["clips"] for g, v in groups.items()} == {"gen_money": 29, "plain": 9}
    assert res.counts == {"train": 38, "val": 4}
    assert sorted({s.reason.split(":")[0] for s in res.skipped}) == ["characters the tokenizer lacks",
                                                                    "duration outside 1-30 s"]
    ids = [c["id"] for c in read(tmp_path / "train" / "gen_money.jsonl.gz")]
    assert ids != sorted(ids, key=lambda x: int(x.split("-")[1]))
    assert set(res.files) == {"train/gen_money.jsonl.gz", "train/plain.jsonl.gz", "groups.json", "val.jsonl.gz"}
    dev = tmp_path / "w" / "dev.jsonl.gz"
    assert head_cuts(tmp_path / "val.jsonl.gz", dev, 2, at_least=1) == 2
    assert head_cuts(tmp_path / "val.jsonl.gz", dev, 2) == 10 == len({c["id"] for c in read(dev)})


def test_an_empty_split_is_an_error(tmp_path):
    with pytest.raises(PrepareError, match="split val is empty"):
        build_cuts(lambda t: "", "bn", 1, probe=lambda p: (16000, 32000, 2))({"val": rows(2)}, tmp_path)


def test_group_name():
    assert group_name({}) == "all" and group_name({"channel": "../x y"}) == "_x_y"


def test_lhotse_reads_the_cuts(tmp_path, tiny_audio_ds):
    lhotse = pytest.importorskip("lhotse")
    root, names = tiny_audio_ds(sr=32000)
    items = [{"sample_id": n, "audio_path": str(root / "files" / n), "text": "আমি।"} for n in names]
    from mlops_backend.prepare import cuts

    cuts.MIN_SECONDS, old = 0.1, cuts.MIN_SECONDS
    try:
        build_cuts(lambda t: "", "bn", 1)({"val": items}, tmp_path / "o")
    finally:
        cuts.MIN_SECONDS = old
    cs = list(lhotse.CutSet.from_jsonl_lazy(tmp_path / "o" / "val.jsonl.gz"))
    assert cs[0].load_audio().shape == (1, 8000) and cs[0].supervisions[0].language == "bn"
