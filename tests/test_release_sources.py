import hashlib
import io
import json
import zipfile

import pytest

from scripts import collect_release_sources as sources


def entry(name, content):
    return {
        "name": name,
        "url": f"https://example.invalid/{name}",
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def test_previous_zip_reuses_only_current_verified_files(tmp_path, monkeypatch):
    previous = tmp_path / "previous.zip"
    with zipfile.ZipFile(previous, "w") as archive:
        archive.writestr("release-sources.json", "old manifest")
        archive.writestr("THIRD_PARTY_NOTICES.md", "old notices")
        archive.writestr("gone.tar.gz", b"preserved")
        archive.writestr("changed.tar.gz", b"old")
        archive.writestr("obsolete.tar.gz", b"obsolete")

    files = {"gone.tar.gz": b"preserved", "changed.tar.gz": b"new", "added.tar.gz": b"added"}
    manifest = tmp_path / "release-sources.json"
    manifest.write_text(json.dumps({"archives": [entry(k, v) for k, v in files.items()]}))
    monkeypatch.setattr(sources, "MANIFEST", manifest)
    monkeypatch.setattr(sources, "OUTPUT", tmp_path / "new.zip")
    requests = []

    def fetch(request, timeout):
        name = request.full_url.split("/")[-1]
        assert name != "gone.tar.gz", "The upstream archive is no longer available"
        requests.append(name)
        return io.BytesIO(files[name])

    monkeypatch.setattr(sources.urllib.request, "urlopen", fetch)
    sources.main(["--previous", str(previous)])
    assert sorted(requests) == ["added.tar.gz", "changed.tar.gz"]
    with zipfile.ZipFile(sources.OUTPUT) as archive:
        assert set(archive.namelist()) == {*files, manifest.name, "THIRD_PARTY_NOTICES.md"}
        assert archive.read(manifest.name) == manifest.read_bytes()
        assert archive.read("THIRD_PARTY_NOTICES.md") == (sources.ROOT / "docs/THIRD_PARTY_NOTICES.md").read_bytes()
        for name, content in files.items():
            assert archive.read(name) == content


def test_unverified_previous_and_upstream_bytes_cannot_replace_output(tmp_path, monkeypatch):
    previous = tmp_path / "previous.zip"
    with zipfile.ZipFile(previous, "w") as archive:
        archive.writestr("lib.tar.gz", b"wrong")
    manifest = tmp_path / "release-sources.json"
    manifest.write_text(json.dumps({"archives": [entry("lib.tar.gz", b"expected")]}))
    monkeypatch.setattr(sources, "MANIFEST", manifest)
    monkeypatch.setattr(sources, "OUTPUT", tmp_path / "output.zip")
    sources.OUTPUT.write_bytes(b"existing")
    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"wrong"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch for lib.tar.gz"):
        sources.main(["--previous", str(previous)])
    assert sources.OUTPUT.read_bytes() == b"existing"
