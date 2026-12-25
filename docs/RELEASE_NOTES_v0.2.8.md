# KOEHA v0.2.8

## Live captions

- Live now redraws only the panels that change in the selected layout.
  When a translation arrives, you can keep reading or selecting text in
  the original transcript without losing your place.
- Live Preview and FloaSub now wait for the speech recognizer to confirm
  words before marking them as stable. A delayed translation or an older
  preview can no longer confirm newer text.
- If a missing model or another startup check prevents Live from starting,
  the previous transcript stays available when you switch layouts.
- Switching layouts keeps the latest line in view, even when text wraps
  onto more lines in a narrow window.

## Updating on Windows x64

- **From v0.2.7**, stop Live, wait for model setup to finish and save
  your edits. Click **Update to 0.2.8** and confirm. To check manually,
  go to **Settings → General → App updates → Check for updates**.
- **From v0.2.6 or earlier**, close KOEHA and run `KOEHA-Setup.exe` to
  update your installation. Your settings, models and session history
  stay in place.

For the portable version, extract `KOEHA-Windows-x64.zip` into a new folder
and keep `_internal` next to `KOEHA.exe`. You can now check the app version
under **Properties → Details → Product version** in File Explorer.

`SHA256SUMS.txt` lists checksums for the installer, the portable ZIP and
`KOEHA-Third-Party-Source.zip`. The installer is unsigned. See
`signature-status.txt` for its Authenticode status.
