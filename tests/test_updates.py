import hashlib
import threading
import tomllib
from pathlib import Path

import httpx
import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from koeha import __version__
from koeha.core import updates
from koeha.core.settings import Settings

CONTENT = b"test installer"
SHA256 = hashlib.sha256(CONTENT).hexdigest()
RELEASE = updates.Update("0.2.10", len(CONTENT), SHA256)


def test_updater_and_installers_agree_with_project_version():
    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert __version__ == version
    setup = (root / "scripts/setup_stub.cs").read_text(encoding="utf-8")
    manifest = (root / "scripts/setup.manifest").read_text(encoding="utf-8")
    portable = (root / "scripts/Install-KOEHA.ps1").read_text(encoding="utf-8")
    file_version = version.partition("rc")[0] + ".0"
    assert f'AssemblyVersion("{file_version}")' in setup
    assert f'AssemblyFileVersion("{file_version}")' in setup
    assert f'<assemblyIdentity version="{file_version}"' in manifest
    assert f"Install KOEHA v{version} " in setup
    assert f'SetValue("DisplayVersion", "{version}")' in setup
    assert f"'DisplayVersion' -Value '{version}'" in portable


def metadata(version="0.2.10"):
    return {
        "tag_name": f"v{version}", "draft": False, "prerelease": False,
        "assets": [{
            "name": updates.INSTALLER, "state": "uploaded", "size": len(CONTENT),
            "digest": f"sha256:{SHA256}",
            "browser_download_url": f"{updates.RELEASES}/download/v{version}/{updates.INSTALLER}",
        }],
    }


def test_update_compares_numeric_versions_and_promotes_release_candidate():
    assert updates.parse_release(metadata(), "0.2.9") == RELEASE
    assert updates.parse_release(metadata(), "0.2.10rc1") == RELEASE
    assert updates.parse_release(metadata(), "0.2.10") is None
    assert updates.parse_release(metadata(), "0.3.0rc1") is None


@pytest.mark.parametrize("patch", [
    {"draft": True}, {"prerelease": True}, {"tag_name": "v1.0.0-beta"}, {"tag_name": "../setup"},
    {"assets": []}, {"assets": metadata()["assets"] * 2},
])
def test_invalid_or_unpublished_release_cannot_be_installed(patch):
    with pytest.raises(updates.UpdateError):
        updates.parse_release(metadata() | patch, "0.1.0")


@pytest.mark.parametrize("patch", [
    {"digest": None}, {"digest": "sha256:abc"}, {"size": 0}, {"size": updates.MAX_BYTES + 1},
    {"state": "open"}, {"browser_download_url": "https://github.com/other/project/setup.exe"},
])
def test_installer_requires_expected_origin_size_and_sha256(patch):
    data = metadata()
    data["assets"][0].update(patch)
    with pytest.raises(updates.UpdateError):
        updates.parse_release(data, "0.1.0")


def test_check_download_and_handoff_reverify_bytes(tmp_path, monkeypatch):
    requests, progress, launched = [], [], []
    cdn = "https://release-assets.githubusercontent.com/example"

    def respond(request):
        requests.append(str(request.url))
        assert "authorization" not in request.headers
        if request.url == updates.LATEST:
            return httpx.Response(200, json=metadata())
        if request.url == RELEASE.url:
            return httpx.Response(302, headers={"Location": cdn})
        return httpx.Response(200, content=CONTENT)

    transport = httpx.MockTransport(respond)
    update = updates.check_for_update(transport=transport, current="0.2.9")
    installer = updates.download_update(update, tmp_path, lambda n, total: progress.append((n, total)),
                                        lambda: False, transport=transport)
    assert requests == [updates.LATEST, RELEASE.url, cdn]
    assert installer.read_bytes() == CONTENT
    assert progress[-1] == (len(CONTENT), len(CONTENT))
    target = tmp_path / "Program & folder"
    monkeypatch.setattr(updates, "desktop_target", lambda: target)
    monkeypatch.setattr(updates, "external_popen", lambda args, **kwargs: launched.append(args))
    updates.launch_update(update, installer)
    assert launched == [[str(installer), "--update", f"--target={target}"]]
    installer.write_bytes(b"X" + CONTENT[1:])
    with pytest.raises(updates.UpdateError):
        updates.launch_update(update, installer)
    assert len(launched) == 1


@pytest.mark.parametrize("location", ["http://github.com/setup", "https://github.com.example.org/setup",
                                      "https://user@github.com/setup", "https://github.com:9090/setup"])
def test_redirect_cannot_leave_github_or_downgrade_tls(tmp_path, location):
    def respond(request):
        assert request.url == RELEASE.url
        return httpx.Response(302, headers={"Location": location})

    with pytest.raises(updates.UpdateError):
        updates.download_update(RELEASE, tmp_path, lambda *_: None, lambda: False,
                                transport=httpx.MockTransport(respond))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("data", [b"", CONTENT[:-1], b"X" + CONTENT[1:], CONTENT + b"extra", CONTENT])
def test_failed_or_cancelled_download_leaves_no_partial_file(tmp_path, data):
    target = tmp_path / updates.INSTALLER
    target.write_bytes(b"previous")
    with pytest.raises(InterruptedError if data == CONTENT else updates.UpdateError):
        updates.download_update(RELEASE, tmp_path, lambda *_: None, lambda: data == CONTENT,
                                transport=httpx.MockTransport(lambda _: httpx.Response(200, content=data)))
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"previous"


def wait_until(predicate):
    for _ in range(300):
        if predicate():
            return
        QTest.qWait(10)
    pytest.fail("Timed out waiting for update worker")


def test_automatic_detection_and_opt_out(studio, monkeypatch):
    seen = []
    monkeypatch.setattr(updates, "desktop_target", lambda: Path("desktop"))
    monkeypatch.setattr(updates, "check_for_update", lambda: seen.append(True) or RELEASE)
    panel = studio.updates_panel
    panel.start_automatic_checks()
    panel.timer.start(10)
    wait_until(lambda: studio.update_button.isVisible())
    assert seen == [True] and RELEASE.version in studio.update_button.text()
    assert panel.timer.interval() == 6 * 60 * 60 * 1000
    panel.automatic.setChecked(False)
    assert not panel.timer.isActive()
    panel._scheduled_check()
    assert not Settings.load(studio.controller.root / "settings.json").check_updates
    assert seen == [True]
    panel.check_button.click()
    wait_until(lambda: len(seen) == 2 and panel.check_button.isEnabled())
    panel.automatic.setChecked(True)
    assert panel.timer.isActive() and panel.timer.interval() == 2500


def test_offline_check_recovers_without_closing_or_downloading(studio, monkeypatch):
    def offline():
        raise httpx.ConnectError("Offline")

    monkeypatch.setattr(updates, "desktop_target", lambda: Path("desktop"))
    monkeypatch.setattr(updates, "check_for_update", offline)
    panel = studio.updates_panel
    panel.check()
    wait_until(panel.check_button.isEnabled)
    assert not studio.update_button.isVisible() and studio.isVisible()
    monkeypatch.setattr(updates, "check_for_update", lambda: RELEASE)
    panel.check()
    wait_until(studio.update_button.isVisible)
    assert panel.dialog is None and panel.release == RELEASE


def test_installer_failure_keeps_app_running(studio, monkeypatch):
    def fail(*_):
        raise OSError("Access denied")

    monkeypatch.setattr(updates, "launch_update", fail)
    studio.install_update(RELEASE, Path("test"))
    assert not studio._closing and studio.isVisible() and studio.banner.isVisible()


def test_update_needs_confirmation_and_never_interrupts_live_or_setup(studio, monkeypatch):
    monkeypatch.setattr(updates, "desktop_target", lambda: Path("desktop"))
    panel = studio.updates_panel
    panel._checked(RELEASE, "")
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *_: messages.append("busy"))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: messages.append("asked") or QMessageBox.No)
    studio.active = True
    panel.request_update()
    studio.active = False
    studio.controller.jobs["test"] = threading.Event()
    panel.request_update()
    studio.controller.jobs.clear()
    panel.request_update()
    assert messages == ["busy", "busy", "asked"] and panel.dialog is None
    assert studio.isVisible() and panel.check_button.isEnabled()


def test_download_cannot_restart_after_a_session_has_started(studio, monkeypatch):
    monkeypatch.setattr(updates, "desktop_target", lambda: Path("desktop"))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    monkeypatch.setattr(updates, "download_update", lambda *_: Path("test"))
    monkeypatch.setattr(updates, "launch_update", lambda *_: pytest.fail("Live session interrupted"))
    panel = studio.updates_panel
    panel._checked(RELEASE, "")
    studio.update_button.click()
    studio.active = True
    wait_until(lambda: panel.dialog is None)
    studio.active = False
    assert studio.isVisible() and studio.banner.isVisible()


def test_confirmed_update_closes_only_after_handoff(studio, monkeypatch):
    launched = []
    monkeypatch.setattr(updates, "desktop_target", lambda: Path("desktop"))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    monkeypatch.setattr(updates, "download_update", lambda *_: Path("test"))
    monkeypatch.setattr(updates, "launch_update", lambda *args: launched.append(args))
    panel = studio.updates_panel
    panel._checked(RELEASE, "")
    studio.update_button.click()
    wait_until(lambda: not studio.isVisible())
    assert launched == [(RELEASE, Path("test"))]
    assert panel.closing and not panel.timer.isActive()
