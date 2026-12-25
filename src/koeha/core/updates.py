"""Check stable GitHub releases and verify the Windows installer before launch."""
import hashlib
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from koeha import __version__
from koeha.core.runtime_tools import external_popen

LATEST = "https://api.github.com/repos/soprice/KOEHA/releases/latest"
RELEASES = "https://github.com/soprice/KOEHA/releases"
INSTALLER = "KOEHA-Setup.exe"
MAX_BYTES = 512 * 1024 * 1024
DOWNLOAD_HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}


class UpdateError(Exception):
    """A release or installer cannot be used safely."""


@dataclass(frozen=True)
class Update:
    version: str
    size: int
    sha256: str

    @property
    def url(self):
        return f"{RELEASES}/download/v{self.version}/{INSTALLER}"


def parse_release(data, current=__version__) -> Update | None:
    if not isinstance(data, dict) or data.get("draft") is not False or data.get("prerelease") is not False:
        raise UpdateError("Expected a published stable release")
    tag = data.get("tag_name")
    if not isinstance(tag, str) or not re.fullmatch(r"v[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}", tag):
        raise UpdateError("Invalid release version")
    version = tag[1:]
    # A stable version supersedes a release candidate with the same numeric version.
    installed, rc, _ = current.partition("rc")
    candidate = tuple(map(int, version.split(".")))
    running = tuple(map(int, installed.split(".")))
    if candidate < running or (candidate == running and not rc):
        return None

    assets = data.get("assets")
    if not isinstance(assets, list):
        raise UpdateError("Missing release assets")
    matches = [a for a in assets if isinstance(a, dict) and a.get("name") == INSTALLER]
    if len(matches) != 1:
        raise UpdateError("Expected one Windows installer")
    asset = matches[0]
    size, digest = asset.get("size"), asset.get("digest")
    if (type(size) is not int or not 0 < size <= MAX_BYTES or asset.get("state") != "uploaded"
            or not isinstance(digest, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest)):
        raise UpdateError("Invalid installer metadata")
    update = Update(version, size, digest[7:])
    if asset.get("browser_download_url") != update.url:
        raise UpdateError("Unexpected installer URL")
    return update


def check_for_update(*, transport=None, current=__version__):
    with httpx.Client(timeout=12, trust_env=False, transport=transport) as client:
        response = client.get(LATEST, headers={"Accept": "application/vnd.github+json"})
        response.raise_for_status()
        return parse_release(response.json(), current)


def _require_github(request):
    url = request.url
    if url.scheme != "https" or url.host not in DOWNLOAD_HOSTS or url.port or url.userinfo:
        raise UpdateError("Unexpected download destination")


def download_update(update, folder: Path, progress, cancelled, *, transport=None) -> Path:
    """Stream into a private partial file. Publish only complete, verified bytes."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / INSTALLER
    digest = hashlib.sha256()
    received = 0
    partial = None
    try:
        with httpx.Client(timeout=30, trust_env=False, follow_redirects=True, max_redirects=4,
                          event_hooks={"request": [_require_github]}, transport=transport) as client:
            with client.stream("GET", update.url) as response:
                response.raise_for_status()
                with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as output:
                    partial = Path(output.name)
                    for chunk in response.iter_bytes(256 * 1024):
                        if cancelled():
                            raise InterruptedError
                        received += len(chunk)
                        if received > update.size:
                            raise UpdateError("Installer too large")
                        output.write(chunk)
                        digest.update(chunk)
                        progress(received, update.size)
        if cancelled():
            raise InterruptedError
        if received != update.size or digest.hexdigest() != update.sha256:
            raise UpdateError("Installer verification failed")
        os.replace(partial, target)
        return target
    finally:
        if partial:
            partial.unlink(missing_ok=True)


def desktop_target() -> Path | None:
    exe = Path(sys.executable)
    if (sys.platform == "win32" and getattr(sys, "frozen", False)
            and exe.name.lower() == "koeha.exe" and (exe.parent / "_internal").is_dir()):
        return exe.parent
    return None


def launch_update(update, installer: Path):
    target = desktop_target()
    if target is None or installer.name != INSTALLER or installer.is_symlink():
        raise UpdateError("Expected the Windows desktop application")
    # Recheck the actual file on disk immediately before launching it.
    with installer.open("rb") as stream:
        if (os.fstat(stream.fileno()).st_size != update.size
                or hashlib.file_digest(stream, "sha256").hexdigest() != update.sha256):
            raise UpdateError("Installer verification failed")
        external_popen([str(installer), "--update", f"--target={target}"], cwd=installer.parent,
                       env=dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1"))
