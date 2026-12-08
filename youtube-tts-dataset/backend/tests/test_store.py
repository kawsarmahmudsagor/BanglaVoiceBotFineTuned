import pytest

from ytds.config import Thresholds
from ytds.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "ytds.db")


def _clip(i, status="auto", video="v1"):
    return {"id": f"{video}_{i:04d}", "idx": i, "start_s": float(i), "end_s": i + 3.0, "status": status}


def test_add_video_dedupes(store):
    ds = store.create_dataset("d", "spk")
    assert store.add_video(ds, "v1", "http://x/v1") is True
    assert store.add_video(ds, "v1", "http://x/v1") is False
    assert len(store.list_videos(ds)) == 1
    assert store.list_videos(ds)[0]["status"] == "queued"


def test_stage_marks_roundtrip(store):
    ds = store.create_dataset("d", "spk")
    store.add_video(ds, "v1", "u")
    assert store.stage_done(ds, "v1", "download") is False
    store.mark_stage(ds, "v1", "download", True)
    assert store.stage_done(ds, "v1", "download") is True
    store.mark_stage(ds, "v1", "download", False)
    assert store.stage_done(ds, "v1", "download") is False


def test_replace_clips_is_idempotent(store):
    ds = store.create_dataset("d", "spk")
    store.add_video(ds, "v1", "u")
    clips = [_clip(0), _clip(1)]
    store.replace_clips(ds, "v1", clips)
    store.replace_clips(ds, "v1", clips)
    assert [c["id"] for c in store.clips(ds, video_id="v1")] == ["v1_0000", "v1_0001"]
    store.replace_clips(ds, "v1", [_clip(0)])
    assert len(store.clips(ds)) == 1


def test_clips_filter_by_status(store):
    ds = store.create_dataset("d", "spk")
    store.add_video(ds, "v1", "u")
    store.replace_clips(ds, "v1", [_clip(0, "auto"), _clip(1, "flagged"), _clip(2, "dropped")])
    assert len(store.clips(ds, statuses=["auto", "flagged"])) == 2
    store.update_clip(ds, "v1_0002", status="approved", text_final="x")
    assert store.clips(ds, statuses=["approved"])[0]["text_final"] == "x"


def test_update_rejects_unknown_columns(store):
    ds = store.create_dataset("d", "spk")
    store.add_video(ds, "v1", "u")
    with pytest.raises(ValueError):
        store.update_video(ds, "v1", **{"status=1; --": "x"})
    with pytest.raises(ValueError):
        store.update_clip(ds, "v1_0000", bogus=1)
    store.update_video(ds, "v1", status="done", title="T")
    assert store.list_videos(ds)[0]["title"] == "T"


def test_thresholds_default_then_saved(store):
    assert store.get_thresholds() == Thresholds()
    store.set_thresholds(Thresholds(min_bn_ratio=0.7))
    assert store.get_thresholds().min_bn_ratio == 0.7


def test_settings_and_datasets(store):
    assert store.get_setting("k") is None
    assert store.get_setting("k", "d") == "d"
    store.set_setting("k", "v")
    store.set_setting("k", "v2")
    assert store.get_setting("k") == "v2"
    ds = store.create_dataset("d", "spk")
    assert store.get_dataset(ds)["speaker"] == "spk"
    assert store.get_dataset("nope") is None
    assert [d["id"] for d in store.list_datasets()] == [ds]


def test_get_clip_speaker_and_delete_video(store):
    ds = store.create_dataset("d", "")
    store.add_video(ds, "v1", "u1")
    store.add_video(ds, "v2", "u2")
    store.mark_stage(ds, "v1", "download", True)
    store.replace_clips(ds, "v1", [_clip(0)])
    store.replace_clips(ds, "v2", [_clip(0, video="v2")])
    assert store.get_clip(ds, "v1_0000")["video_id"] == "v1"
    assert store.get_clip(ds, "nope") is None
    store.set_dataset_speaker(ds, "Rahim")
    assert store.get_dataset(ds)["speaker"] == "Rahim"
    store.delete_video(ds, "v1")
    assert [v["id"] for v in store.list_videos(ds)] == ["v2"]
    assert [c["id"] for c in store.clips(ds)] == ["v2_0000"]
    assert not store.stage_done(ds, "v1", "download")


def test_update_clip_if_applies_only_when_unchanged(store):
    ds = store.create_dataset("d", "spk")
    store.add_video(ds, "v1", "u")
    store.replace_clips(ds, "v1", [_clip(0, status="flagged")])
    expect = {"status": "flagged", "text_final": None}
    assert store.update_clip_if(ds, "v1_0000", expect, text_final="machine") is True
    assert store.get_clip(ds, "v1_0000")["text_final"] == "machine"

    store.update_clip(ds, "v1_0000", text_final="human", status="approved")
    assert store.update_clip_if(ds, "v1_0000", {"status": "flagged", "text_final": "machine"},
                                text_final="machine 2") is False
    c = store.get_clip(ds, "v1_0000")
    assert (c["status"], c["text_final"]) == ("approved", "human")
    with pytest.raises(ValueError):
        store.update_clip_if(ds, "v1_0000", {"bogus": 1}, text_final="x")


_OLD_SCHEMA = """
CREATE TABLE datasets(
  id TEXT PRIMARY KEY, name TEXT UNIQUE, speaker TEXT, created REAL);
CREATE TABLE videos(
  dataset_id TEXT, id TEXT, url TEXT, title TEXT, channel TEXT, upload_date TEXT,
  duration_s REAL, license TEXT, status TEXT DEFAULT 'queued', error TEXT, warning TEXT,
  PRIMARY KEY(dataset_id, id));
CREATE TABLE stages(
  dataset_id TEXT, video_id TEXT, stage TEXT, done INTEGER, updated REAL,
  PRIMARY KEY(dataset_id, video_id, stage));
CREATE TABLE clips(
  dataset_id TEXT, id TEXT, video_id TEXT, idx INTEGER, start_s REAL, end_s REAL,
  dnsmos REAL, speaker_sim REAL, drop_reason TEXT, text_a TEXT, text_b TEXT, cer REAL,
  text_en TEXT, text_translated TEXT, text_final TEXT, text_source TEXT, status TEXT,
  no_punct INTEGER DEFAULT 0,
  PRIMARY KEY(dataset_id, id));
CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT);
"""


def _old_db(path, thresholds=None):
    import sqlite3

    db = sqlite3.connect(str(path))
    db.executescript(_OLD_SCHEMA)
    db.execute("INSERT INTO datasets VALUES ('ds','d','spk',1.0)")
    db.execute("INSERT INTO videos(dataset_id, id, url, status) VALUES ('ds','v1','u','done')")
    db.execute(
        "INSERT INTO clips(dataset_id, id, video_id, idx, start_s, end_s, text_a, status) "
        "VALUES ('ds','v1_0000','v1',0,0,3,'x','auto')"
    )
    for st in ("segment", "transcribe"):
        db.execute("INSERT INTO stages VALUES ('ds','v1',?,1,1.0)", (st,))
    if thresholds is not None:
        db.execute("INSERT INTO settings VALUES ('thresholds', ?)", (thresholds,))
    db.commit()
    db.close()


def test_old_db_gains_columns_and_keeps_rows(tmp_path):
    path = tmp_path / "old.db"
    _old_db(path)
    s = Store(path)
    v = s.list_videos("ds")[0]
    assert v["origin"] is None or v["origin"] == "dashboard"
    assert s.get_clip("ds", "v1_0000")["text_a"] == "x"
    s.update_clip("ds", "v1_0000", flag="disagree", text_pick="b", score_a=0.5, score_b=0.9, range_idx=1)
    assert s.get_clip("ds", "v1_0000")["text_pick"] == "b"
    s.update_video("ds", "v1", origin="studio", source="local", cuts="[[0,1]]", media="m", model_a="a", model_b="b",
                   removed="[[1,2]]")
    assert s.list_videos("ds")[0]["removed"] == "[[1,2]]"


def test_stage_marks_migrated(tmp_path):
    path = tmp_path / "old.db"
    _old_db(path)
    s = Store(path)
    for st in ("cut", "pieces", "transcribe_a", "transcribe_b", "punctuate_pieces", "group", "select"):
        assert s.stage_done("ds", "v1", st)
    assert s.stage_done("ds", "v1", "segment")


def test_stage_migration_keeps_existing_marks(tmp_path):
    path = tmp_path / "old.db"
    _old_db(path)
    s = Store(path)
    s.mark_stage("ds", "v1", "cut", False)
    s2 = Store(path)
    assert not s2.stage_done("ds", "v1", "cut")


def test_new_pipeline_auto_clips_move_to_review_on_open(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    ds = s.create_dataset("d", "spk")
    s.add_video(ds, "v1", "u")
    s.replace_clips(ds, "v1", [
        {"id": f"v1_{i:04d}", "idx": i, "start_s": i, "end_s": i + 1, "status": st, "text_pick": pick}
        for i, (st, pick) in enumerate([("auto", "b"), ("flagged", "a"), ("approved", "b"), ("dropped", "b"),
                                        ("auto", None), ("flagged", None)])
    ])
    s2 = Store(tmp_path / "db.sqlite")
    assert [c["status"] for c in s2.clips(ds)] == ["needs_review", "needs_review", "approved", "dropped",
                                                   "auto", "flagged"]  # legacy clips (no pick) unchanged


def test_threshold_migration_keeps_user_values(tmp_path):
    path = tmp_path / "old.db"
    _old_db(path, '{"clip_min_s": 2.0, "clip_max_s": 15.0, "dnsmos_min": 3.4, "merge_gap_s": 0.3}')
    t = Store(path).get_thresholds()
    assert (t.clip_min_s, t.clip_max_s, t.dnsmos_min) == (8.0, 30.0, 3.4)  # v1 then v2
    path2 = tmp_path / "old2.db"
    _old_db(path2, '{"clip_min_s": 2.0, "clip_max_s": 20.0}')
    t2 = Store(path2).get_thresholds()
    assert (t2.clip_min_s, t2.clip_max_s) == (8.0, 20.0)


def test_pieces_roundtrip_and_delete(store):
    ds = store.create_dataset("d", "spk")
    store.add_video(ds, "v1", "u")
    store.replace_pieces(ds, "v1", [
        {"idx": 1, "range_idx": 0, "start_s": 4.0, "end_s": 6.0},
        {"idx": 0, "range_idx": 0, "start_s": 0.0, "end_s": 4.0},
    ])
    store.update_piece(ds, "v1", 0, text_a="ক", broken=0)
    ps = store.pieces(ds, "v1")
    assert [p["idx"] for p in ps] == [0, 1]
    assert ps[0]["text_a"] == "ক"
    with pytest.raises(ValueError):
        store.update_piece(ds, "v1", 0, nope=1)
    store.delete_video(ds, "v1")
    assert store.pieces(ds, "v1") == []


def test_add_video_studio(store):
    ds = store.create_dataset("d", "spk")
    assert store.add_video(ds, "local_abc", "file", origin="studio", source="local", status="fetching")
    v = store.list_videos(ds)[0]
    assert v["status"] == "fetching"
    assert (v["origin"], v["source"]) == ("studio", "local")


def test_threshold_migration_runs_once(tmp_path):
    path = tmp_path / "old.db"
    _old_db(path, '{"clip_min_s": 2.0, "clip_max_s": 15.0}')
    s = Store(path)
    assert s.get_thresholds().clip_max_s == 30.0
    s.set_thresholds(Thresholds(clip_min_s=2.0, clip_max_s=15.0))
    t = Store(path).get_thresholds()
    assert (t.clip_min_s, t.clip_max_s) == (2.0, 15.0)


def test_fresh_db_user_old_values_survive_restart(tmp_path):
    path = tmp_path / "new.db"
    Store(path).set_thresholds(Thresholds(clip_max_s=15.0))
    assert Store(path).get_thresholds().clip_max_s == 15.0


def test_segment_without_transcribe_does_not_imply_new_marks(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    _old_db(path)
    db = sqlite3.connect(str(path))
    db.execute("DELETE FROM stages WHERE stage='transcribe'")
    db.commit()
    db.close()
    s = Store(path)
    for st in ("cut", "pieces", "transcribe_a", "transcribe_b", "punctuate_pieces", "group", "select"):
        assert not s.stage_done("ds", "v1", st)


def _v1_done_db(path, thresholds):
    _old_db(path, thresholds)
    import sqlite3

    db = sqlite3.connect(str(path))
    db.execute("INSERT INTO settings VALUES ('thresholds_migrated', '1')")
    db.commit()
    db.close()


def test_threshold_migration_v2_moves_old_defaults(tmp_path):
    path = tmp_path / "v1.db"
    _v1_done_db(path, '{"clip_min_s": 15.0, "clip_max_s": 25.0}')
    t = Store(path).get_thresholds()
    assert (t.clip_min_s, t.clip_max_s, t.end_pause_s) == (8.0, 30.0, 0.3)


def test_threshold_migration_v2_keeps_user_values(tmp_path):
    path = tmp_path / "v1.db"
    _v1_done_db(path, '{"clip_min_s": 12.0, "clip_max_s": 20.0}')
    t = Store(path).get_thresholds()
    assert (t.clip_min_s, t.clip_max_s) == (12.0, 20.0)


def test_threshold_migration_v2_runs_once(tmp_path):
    path = tmp_path / "v1.db"
    _v1_done_db(path, '{"clip_min_s": 15.0, "clip_max_s": 25.0}')
    s = Store(path)
    s.set_thresholds(Thresholds(clip_min_s=15.0, clip_max_s=25.0))
    t = Store(path).get_thresholds()
    assert (t.clip_min_s, t.clip_max_s) == (15.0, 25.0)


def test_pieces_gain_stt_source(tmp_path):
    import sqlite3

    path = tmp_path / "p.db"
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE pieces(dataset_id TEXT, video_id TEXT, idx INTEGER, range_idx INTEGER, start_s REAL, "
               "end_s REAL, text_a TEXT, text_b TEXT, a_tokens INTEGER, a_compression REAL, "
               "a_retry_failed INTEGER DEFAULT 0, text TEXT, broken INTEGER DEFAULT 0, no_punct INTEGER DEFAULT 0, "
               "PRIMARY KEY(dataset_id, video_id, idx))")
    db.commit()
    db.close()
    s = Store(path)
    ds = s.create_dataset("d", "spk")
    s.add_video(ds, "v1", "u")
    s.replace_pieces(ds, "v1", [{"idx": 0, "range_idx": 0, "start_s": 0.0, "end_s": 1.0}])
    s.update_piece(ds, "v1", 0, stt_source="elevenlabs")
    assert s.pieces(ds, "v1")[0]["stt_source"] == "elevenlabs"


def test_stt_provider_default_and_unknown(store):
    assert store.stt_provider() == "local"
    store.set_setting("stt_provider", "elevenlabs")
    assert store.stt_provider() == "elevenlabs"
    store.set_setting("stt_provider", "bogus")
    assert store.stt_provider() == "local"


def test_old_ab_layout_is_swapped_once(tmp_path):
    """Model A was Qwen and B Whisper (b_* stats); now A is Whisper and B Qwen. The data is swapped on first open."""
    import sqlite3

    path = tmp_path / "old.db"
    Store(path)._db.close()
    db = sqlite3.connect(path)
    for col in ("tokens", "compression", "retry_failed"):
        db.execute(f"ALTER TABLE pieces RENAME COLUMN a_{col} TO b_{col}")
    db.execute("INSERT INTO pieces(dataset_id, video_id, idx, text_a, text_b, b_tokens, b_compression, b_retry_failed) "
               "VALUES ('d', 'v', 0, 'qwen', 'whisper', 7, 2.5, 1)")
    db.execute("INSERT INTO clips(dataset_id, id, text_a, text_b, score_a, score_b, text_pick) "
               "VALUES ('d', 'c1', 'qwen', 'whisper', 0.9, 0.4, 'a')")
    db.execute("INSERT INTO clips(dataset_id, id, text_a, text_b, text_pick) VALUES ('d', 'legacy', 'only', NULL, NULL)")
    db.execute("INSERT INTO videos(dataset_id, id, model_a, model_b) VALUES ('d', 'v', 'qwen3-asr-bn-ft1', 'whisper-bn-ft1')")
    db.execute("INSERT INTO stages VALUES ('d', 'v', 'transcribe_a', 1, 0), ('d', 'v', 'transcribe_b', 0, 0)")
    db.execute("INSERT INTO settings VALUES ('model_a', 'qwen3-asr-bn-sayedshaun'), ('model_b', 'whisper-bn-mozilla')")
    db.commit()
    db.close()

    for _ in range(2):  # the second open must not swap back
        s = Store(path)
        p = s.pieces("d", "v")[0]
        assert (p["text_a"], p["text_b"], p["a_tokens"], p["a_compression"], p["a_retry_failed"]) == \
            ("whisper", "qwen", 7, 2.5, 1)
        clips = {c["id"]: c for c in s.clips("d")}
        c1 = clips["c1"]
        assert (c1["text_a"], c1["text_b"], c1["score_a"], c1["score_b"], c1["text_pick"]) == \
            ("whisper", "qwen", 0.4, 0.9, "b")
        assert (clips["legacy"]["text_a"], clips["legacy"]["text_pick"]) == ("only", None)
        v = s.list_videos("d")[0]
        assert (v["model_a"], v["model_b"]) == ("whisper-bn-ft1", "qwen3-asr-bn-ft1")
        assert (s.stage_done("d", "v", "transcribe_a"), s.stage_done("d", "v", "transcribe_b")) == (False, True)
        assert (s.get_setting("model_a"), s.get_setting("model_b")) == ("whisper-bn-mozilla", "qwen3-asr-bn-sayedshaun")
        s._db.close()


def test_pieces_gain_words(store):
    ds = store.create_dataset("d", "spk")
    store.add_video(ds, "v1", "u")
    words = [{"text": "আমি", "start": 0.1, "end": 0.4}]
    store.replace_pieces(ds, "v1", [{"idx": 0, "range_idx": 0, "start_s": 0.0, "end_s": 1.0, "words": words},
                                    {"idx": 1, "range_idx": 0, "start_s": 1.0, "end_s": 2.0}])
    got = store.pieces(ds, "v1")
    assert got[0]["words"] == words and got[1]["words"] is None  # JSON in, list out


def test_migration_adds_tts_schema_to_old_db(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    db = sqlite3.connect(str(path))
    db.executescript(
        "CREATE TABLE datasets(id TEXT PRIMARY KEY, name TEXT UNIQUE, speaker TEXT, created REAL);"
        "CREATE TABLE videos(dataset_id TEXT, id TEXT, url TEXT, title TEXT, channel TEXT, upload_date TEXT,"
        " duration_s REAL, license TEXT, status TEXT DEFAULT 'queued', error TEXT, warning TEXT,"
        " origin TEXT, source TEXT, cuts TEXT, media TEXT, model_a TEXT, model_b TEXT, removed TEXT,"
        " PRIMARY KEY(dataset_id, id));"
        "INSERT INTO datasets VALUES('d1','old','spk',1.0);"
        "INSERT INTO videos(dataset_id, id, url) VALUES('d1','v1','u');"
    )
    db.commit()
    db.close()
    s = Store(path)
    assert s.get_dataset("d1")["kind"] == "youtube"
    assert s.takes("d1", "v1_0001") == []
    s.update_video("d1", "v1", side="seller", chars_used=5)
    v = s.list_videos("d1")[0]
    assert (v["side"], v["chars_used"], v["pilot"]) == ("seller", 5, 0)


def test_takes_choose_and_delete(store):
    ds = store.create_dataset("d", "spk")
    store.add_video(ds, "b1", "u")
    cid = "b1_0001"
    assert store.chosen_take(ds, cid) is None
    assert store.add_take(ds, cid, seed=1, raw_file="a.pcm", fmt="pcm_24000", chars=10) == 1
    assert store.add_take(ds, cid, seed=2, raw_file="b.pcm", fmt="pcm_24000", chars=10) == 2
    assert [t["chosen"] for t in store.takes(ds, cid)] == [0, 1]
    assert store.chosen_take(ds, cid)["take"] == 2
    store.update_take(ds, cid, 2, wav_file="b.wav", scribe_text="x", cer=0.1)
    assert store.chosen_take(ds, cid)["wav_file"] == "b.wav"
    with pytest.raises(ValueError):
        store.update_take(ds, cid, 2, seed=5)
    assert store.choose_take(ds, cid, 1) is True
    assert [t["chosen"] for t in store.takes(ds, cid)] == [1, 0]
    assert store.choose_take(ds, cid, 9) is False
    assert store.chosen_take(ds, cid)["take"] == 1
    store.delete_video(ds, "b1")
    assert store.takes(ds, cid) == []


def test_create_dataset_elevenlabs_fields(store):
    ds = store.create_dataset("el", "lina", kind="elevenlabs", voice_id="vid", voice_name="Lina", tts_model="eleven_v3")
    d = store.get_dataset(ds)
    assert (d["kind"], d["voice_id"], d["voice_name"], d["tts_model"]) == ("elevenlabs", "vid", "Lina", "eleven_v3")
    d2 = store.get_dataset(store.create_dataset("yt", "spk"))
    assert d2["kind"] == "youtube" and d2["voice_id"] is None


def test_stages_of():
    from ytds.pipeline import EL_STAGES, STAGES, stages_of
    assert EL_STAGES == ("parse", "generate", "prepare", "check", "transliterate")
    assert stages_of({"origin": "elevenlabs"}) == EL_STAGES
    assert stages_of({"origin": "dashboard"}) == STAGES
    assert stages_of({}) == STAGES
