from pathlib import Path
import pytest
from voicebot.config import REPO_ROOT
from voicebot.catalog import CatalogError, by_slug, for_role, load_catalog

POOL = Path(__file__).parent / "fixtures" / "en_pool.toml"
CATALOG = REPO_ROOT / "server" / "voicebot" / "catalog.toml"
def write(tmp_path, body): p = tmp_path / "c.toml"; p.write_text(body); return p
BASE = 'slug="{s}"\nkind="stt"\nrole="{r}"\nengine="faster_whisper"\nmodel="tiny.en"\ndevice="cuda"\nfamily="fw"\n'

def test_en_pool_fixture_is_valid():
    e = load_catalog(POOL); assert len(e) == 6
    assert {x.slug for x in for_role(e, "stt", "realtime")} == {"nemotron-rt"}
    assert by_slug(e)["nemotron-rt"].streaming and by_slug(e)["kokoro"].voice == "af_heart"

def _families_ok(entries) -> bool:
    # kroko-onnx installs its own libonnxruntime.so (1.17.1) into sherpa_onnx/lib/, which breaks sherpa-onnx 1.13.4.
    return not {"sherpa", "kroko"} <= {x.family for x in entries}

def test_server_catalog_never_mixes_sherpa_and_kroko(tmp_path):
    assert _families_ok(load_catalog(CATALOG))
    # The Bangla catalog has neither family, so the rule is also checked on a catalog that has both.
    entry = lambda s, f: "[[entry]]\n" + BASE.format(s=s, r="final").replace('family="fw"', f'family="{f}"')
    assert not _families_ok(load_catalog(write(tmp_path, entry("a-sherpa", "sherpa") + entry("b-kroko", "kroko"))))
    assert _families_ok(load_catalog(write(tmp_path, entry("a-sherpa", "sherpa") + entry("b-fw", "fw"))))

@pytest.mark.parametrize("slug,role,msg", [("whisper-x", "realtime", "-rt"), ("whisper-x-rt", "final", "-rt"),
                                           ("Bad_Slug", "final", "slug")])
def test_slug_rules(tmp_path, slug, role, msg):
    with pytest.raises(CatalogError, match=msg): load_catalog(write(tmp_path, "[[entry]]\n" + BASE.format(s=slug, r=role)))

def test_duplicate_and_worker_group(tmp_path):
    one = "[[entry]]\n" + BASE.format(s="a-rt", r="realtime")
    with pytest.raises(CatalogError, match="duplicate"): load_catalog(write(tmp_path, one + one))
    with pytest.raises(CatalogError, match="group"): load_catalog(write(tmp_path, one + 'runtime="worker"\n'))

def test_bad_fetch(tmp_path):
    with pytest.raises(CatalogError, match="fetch"):
        load_catalog(write(tmp_path, "[[entry]]\n" + BASE.format(s="a", r="final") + 'fetch="ftp:x"\n'))

def test_sherpa_entries_point_at_fetched_models():                         # final review
    e = by_slug(load_catalog(POOL))
    for slug in ("sherpa-parakeet-v3", "nemotron-rt"):
        assert e[slug].options.get("download_root") == "models/sherpa-onnx", slug
