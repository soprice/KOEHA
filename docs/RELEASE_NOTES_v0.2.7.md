# KOEHA v0.2.7

## Updating on Windows x64

- From **0.2.7rc1**, stop Live, wait for model setup to finish, save your
  edits and click **Update to 0.2.7**. You can also use **Settings → General
  → App updates → Check for updates**. Confirm to download, verify and
  install the update. KOEHA reopens automatically.
- From **v0.2.6 or earlier**, close KOEHA and run `KOEHA-Setup.exe` once
  to upgrade. Settings, models and history stay in place.
- The Windows app now checks for stable GitHub releases on startup and
  every six hours. You can turn off automatic checks in Settings.

## Live captions and recognition

- FloaSub keeps pending translations when a later caption is empty and
  clears stale previews when the source changes.
- Live input changes drain buffered audio to preserve sentence endings.
  If a source disappears during startup or capture, select another source
  in the same session.
- Kim Vocal 2 checks cached model contents, including same-size corruption.
  The Windows bundle includes the CUDA vocal helpers for Music/Vocal.
- Cohere setup checks for the required GGUF backend before use.

## Downloads

- `KOEHA-Setup.exe` installs or updates the Windows app.
- `KOEHA-Windows-x64.zip` contains the portable build.
- `KOEHA-Third-Party-Source.zip` contains sources for bundled libraries.
- `SHA256SUMS.txt` lists package checksums. The installer is unsigned.
  See `signature-status.txt` for its Authenticode status.
