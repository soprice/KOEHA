# Validation

## Published Windows update · v0.2.7 · 2026-12-25

**Live GitHub release.** The [v0.2.7 release](https://github.com/soprice/KOEHA/releases/tag/v0.2.7)
points to `434b845`. The test used the unmodified Windows 0.2.7rc1 installer
from [the RC build](https://github.com/soprice/KOEHA/actions/runs/51745173830)
in a separate installation and data directory. The app contacted GitHub
directly. No mock responses, version overrides or preloaded update files
were used.

1. On startup, the Thai UI offered 0.2.7 automatically. Settings showed
   0.2.7rc1 as the current version and a 134.4 MB download.
2. After confirmation in the app, KOEHA downloaded the 134,383,104-byte
   installer, exited and launched setup. The installer reopened the app
   in the original directory. The cached installer matched the published
   SHA-256 and the new executable matched the portable ZIP.
3. Settings showed 0.2.7. Both startup and manual checks reported no newer
   stable release. No partial download remained.
4. The history page retained the test session, caption and Thai translation.
   Settings were byte-identical. A placeholder in the models directory and
   an unrelated file in the installation directory were preserved. This
   test did not modify the user's installed models or settings.

**Release checks.** The [Windows build](https://github.com/soprice/KOEHA/actions/runs/51760873222)
passed Ruff, 508 tests with one optional skip and the installer lifecycle
check. All 509 tests passed locally with Torch. A separate v0.2.6 upgrade
and uninstall preserved the test data. The source manifest, notices and
23 archive hashes matched the existing third-party source bundle. All five
draft assets were downloaded and compared with the local files before
publication. The public asset digests matched. The installer is unsigned.

## Windows in-app updates · 0.2.7rc1 · 2026-12-25

**Public GitHub endpoint.** An anonymous check against `soprice/KOEHA`
returned v0.2.6. With a simulated installed version of 0.2.5, the client
downloaded the real 134,183,936-byte `KOEHA-Setup.exe` through GitHub's
redirect and matched its SHA-256 asset digest. With 0.2.7rc1 as the installed
version, the client offered no downgrade.

**Windows installer.** The published v0.2.6 installer created a disposable
installation in a path containing Thai text, spaces and an ampersand. With
its executable running, the new installer waited for the process to exit.
The executable remained unchanged during a three-second observation and
matched the new desktop build after the old process ended. The lifecycle
check also rejected an update to an empty target and passed installation,
upgrade, uninstall and data preservation.

**Simulated release.** The desktop test harness supplied a future v0.2.7
response, the local RC installer bytes, a temporary target and confirmation.
The real Qt timer, downloader, installer and restart ran. The installed
executable matched the build, and the disposable profile retained settings,
session history, a model placeholder and an unrelated file. Native Qt
rendering was checked in Thai at 920 × 650 and English at 1220 × 840.
No new public release was published or installed from GitHub in this test.

**Automated checks.** Ruff, the wheel and the Windows build passed. The
locked development environment passed 508 tests and skipped the optional
Torch test. All 509 passed with the installed Torch packages. The update
tests use mock HTTP responses for network failures, cancellation, invalid
release metadata, redirect restrictions and corrupt or replaced downloads.

## Live input, FloaSub and GPU inference · 2026-12-25

Windows 11 Pro x64 build 26300, Core i7-14700F, 32 GiB RAM, Python 3.12.16,
RTX 5080 (16,303 MiB, compute capability 12.0), WDDM driver 621.47.
The driver reported CUDA 13.5 and 14,938 MiB free at inventory time.
The isolated Cohere interpreter used CrispASR 0.8.57+cuda and PyTorch
2.11.0+cu128. The installed llama.cpp runtimes used Vulkan for Qwen3 ASR
and CUDA 13.4 for built-in translation. Gemma 4 E2B was absent.
No additional model weights were downloaded.

### Local model comparison

Compared a source export of `origin/main` at `2394467` with the updated
`fix/live-audio-floasub-vocal` branch based on `0eccd60`. Three pairs of
runs used the same interpreters, local weights and inputs. The order was
main first, branch first, main first. Each run started fresh processes with
warm file caches in the order below. Startup includes warmup. Each ASR call
used one 2.88–3.06 s English Windows speech synthesis clip at 16 kHz mono.
Translation used the corresponding short sentences, a built-in profile at
temperature zero and the normal subtitle context. Each run repeated the
three inputs twice.

Values are medians of three starts and 18 individual requests per revision.
The last two columns show the highest observed branch readings from NVML
sampled every 50 ms across the whole GPU, including the desktop.

| Model | Main start (s) | Branch start (s) | Main request (ms) | Branch request (ms) | Peak MiB | Peak GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2 Q8_0, CUDA | 1.642 | 1.607 | 83.5 | 75.5 | 4,064 | 47% |
| Qwen3 ASR 1.7B Q8_0, Vulkan | 2.085 | 2.105 | 54.5 | 54 | 4,331 | 69% |
| Qwen 3.5 4B Q4_K_M, CUDA | 1.503 | 1.547 | 137 | 135.5 | 4,397 | 72% |
| Gemma 4 E4B Q4_K_M, CUDA | 2.059 | 2.022 | 143 | 144 | 4,755 | 78% |
| Cohere with Kim Vocal 2 CUDA FP16 | 3.363 | 3.434 | 76 + 72.5 | 76 + 72.5 | 4,689 | 60% |

The final row separates vocal processing from ASR. Kim verification took
45–51 ms on the branch compared with 0–5 ms for the legacy receipt on main.
The small sample and overlapping latency ranges limit performance conclusions.
One second after closing each branch runtime, GPU memory was within 73 MiB
of its starting value across all 15 runs.

**First launches.** The first observed starts on the incoming branch took
38.664, 17.852, 3.073, 3.748 and 63.779 seconds respectively. The first
Cohere worker logged 37.00 s in ASR load and 0.75 s in warmup. The first
Kim load and warmup took 61.77 s. Other GPU activity varied during this
pass. No OS or driver cache was cleared, so these are cold-start observations
only. Warm branch runs spent 420–430 ms warming Cohere, 67–70 ms on Qwen3
ASR warmup and 1.83–1.85 s loading and warming Kim.

**Fallback runs.** Hiding CUDA devices for one process produced CPU Cohere
inference at a median 377.5 ms over six requests. Qwen3 ASR with the local
ONNX Runtime 1.24.4 DirectML separator preserved all three clip lengths and
last words. Separation took 62–67 ms. A separate test directory exposed
only the Vulkan translation runtime. Qwen and Gemma both translated six
requests on each of two passes. First-pass startup took 7.573 and 9.086 s,
with individual requests as high as 1,209 and 628 ms. Repeated startup took
2.053 and 2.484 s. This tested backend selection when CUDA was unavailable,
leaving recovery from a mid-session GPU failure untested.

### Live WASAPI and recovery

Two live sessions used synthetic English speech through a Windows playback
process, system loopback (48 kHz), application loopback (44.1 kHz) and a
physical microphone (48 kHz). The microphone check measured capture and
sample counts only. Each session switched to a process during model loading,
closed it before capture, recovered, then switched to a running process and
closed it after capture opened. Both errors allowed another selection with
the same session and recognizer process. Previously, an open process exiting
ended capture silently.

| Profile | ASR and local English → Thai translation | Switch to first PCM, ms in order | Stop to idle |
| --- | --- | --- | --- |
| Speech | Qwen3 ASR + Gemma 4 E4B | 14, 52, 172, 113, 13, 47 | 585 ms |
| Music/Vocal | Cohere + CUDA Kim + Qwen 3.5 4B | 15, 52, 191, 111, 14, 49 | 332 ms |

Destinations were application, system, microphone, application, replacement
application and system. The first PCM buffer can be silent. The last word of
each of the six test sentences was recognized in the expected window. All six
translations arrived in order. Injecting an empty final into FloaSub after
each source final preserved the pending real translation. Smart Dual and
Committed Only displayed it after 504–514 ms with a 500 ms delay. Live Single
displayed it after 100–210 ms. The empty event was controlled by the test.

Replaying real source and translation pairs with an intervening empty caption
through native Qt widgets reproduced the issue on main in Smart Dual and
Committed Only. All 12 branch checks passed across both profiles, the three
modes, English at 920 × 650 and Thai at 1220 × 840. The windows were rendered
offscreen using the Windows Qt backend.

In a separate microphone test, the consumer paused for 230 ms after its first
buffer, then requested a switch. Twelve accepted callbacks corresponded to
3,840 samples at 16 kHz. Three runs per revision returned 304 samples on
`2394467`, 320 on `0eccd60` and all 3,840 after the callback queue fix.
The test retained counts only.

### Timed replay and synchronization

The live pipeline also received paced PCM in memory, bypassing device capture.
Three synthesized phrases repeated every four seconds with a 650 ms pause
threshold. The table shows median time from the audio window end to the ASR
final, then from that final to translation and to the two delayed overlay
modes. These are application timestamps, excluding display scanout.

| Profile and models as above | Duration | Finals / drafts translated | ASR | Translation and Live Single | Smart Dual and Committed Only (350 ms delay) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Music/Vocal | 360 s | 90 / 180 | 153 ms | 120 ms | 360 ms |
| Speech | 60 s | 15 / 30 | 59 ms | 129 ms | 359 ms |

Device-wide VRAM before, at peak and about 2.5 seconds after shutdown was
1,371 / 8,332 / 1,292 MiB for Music/Vocal and 1,293 / 8,362 / 1,291 MiB for
Speech. Peak utilization was 77% and 78% respectively. Other development
checks ran during part of the Music/Vocal replay.

Both runs completed without session errors. All three playback modes presented
every translated final in order. Temporary SQLite history contained 105 translated
finals with non-overlapping windows. Matching source IDs and Thai script were
checked. Human speech through the microphone, singing accuracy, device hot-plug,
exclusive fullscreen, multi-hour stability and translation quality remain untested.

### Cache integrity and packaging

The test copied the installed 66,759,214-byte Kim Vocal 2 file and its legacy
receipt. A single flipped bit with size and modification time preserved was
accepted on `2394467` and rejected on this branch. Both rejected a truncated
copy. A network guard stopped repair before any transfer. The valid copy passed
without a request. The unit test separately exercises repair with mock bytes.

An isolated Python import of the previous desktop file layout failed to find
the CUDA separator. The rebuilt package supplied both helper modules. Its
external worker loaded the real weights on CUDA FP16 and processed 67,451
samples in 73 ms after warmup. The packaged executable also transcribed
a clip to SRT with the worker reporting `device=cuda vocal_gpu=1`.
The managed Transformers environment alone lacked CrispASR. Cohere tests
used an explicitly selected interpreter.

### Automated checks

The locked development environment passed Ruff and 478 tests, skipping one
optional Torch test. With the installed CUDA Torch packages available, all
479 passed. The wheel, Windows desktop build, portable ZIP checks and disposable
setup, upgrade, uninstall and data-preservation tests passed. Tests using
simulated devices or mock HTTP responses are separate from the hardware runs.

## Earlier CPU validation of live input and FloaSub

### Automated checks on Windows

Python 3.12 with PyTorch 2.9.1 CPU passed all 472 tests. On Python 3.13,
both the standard and Microsoft Store installations passed 471 tests and
skipped the optional PyTorch test. Ruff and the wheel build passed.
Offscreen Qt checks covered English and Thai at 920 × 650 and 1220 × 840.

The suite uses synthetic samples, simulated capture devices and a small
mock download to exercise cache corruption. The hardware results above
supplement this earlier run.

### Hardware checklist for future runs

Use test speech and a temporary session. Record the Windows build, audio sample
rates, recognition model, translation backend and GPU driver with the results.
Keep recordings, credentials and device identifiers out of public reports.

- [ ] Switch between system audio, a microphone and a running application while
  speaking. Check that the last words from one input stay with that input,
  the next line starts cleanly and the recognizer stays loaded.
- [ ] During model loading, switch to a test application and close it before
  capture starts. Select a working input after the error. Confirm transcription
  resumes in the same session. Repeat the switch while already listening.
- [ ] With delayed translations, compare Smart Dual and Committed Only against
  the transcript. A discarded noise preview must leave earlier translations
  intact. Switch to Live Single and check that cleared drafts stay hidden.
- [ ] Start Music/Vocal twice with a valid cached Kim Vocal 2 model. Check
  startup time, verify that no model download occurs and confirm which backend
  runs separation. On a CUDA machine, also check the shared worker and VRAM
  release after Stop.

## FloaSub and application audio · 2026-11-17

On Windows 11 Pro (build 26300), Ruff passed and Pytest passed all 362 tests on
Python 3.12 and 3.13. `scripts/check.ps1` synced locked dependencies, ran Ruff
and Pytest, and built the wheel. The UI, overlay playback, caption appearance
and connection tests also passed with the native Qt Windows backend (78 tests).

- Opened Overlay Studio and compared its four-part sample preview with the
  floating caption window. Enabled and unlocked click-through from Overlay Studio.
- Captured a 500 Hz test tone from the selected Windows process while another
  process played 1300 Hz. The captured signal isolated the selected process.
- Replayed synthesized English speech through application loopback and the local
  Qwen3 ASR runtime. The session produced seven draft translations and three
  ordered final translations using a localhost mock API. The smoke test verified
  source-reference messages, Temperature and Top P, and finalized history.
- Deterministic tests cover stale draft responses, draft toggles during startup,
  queue cancellation at Stop, and settings migration with overlay, application
  audio and sampling fields in the same file.

This run used generated audio and a mock translation API. Physical microphone
input, device hot-plug, external providers and overlays in exclusive fullscreen
were outside its coverage. The pull request's Windows CI covers the installer build
and lifecycle on GitHub Actions.

## Windows and runtime checks · v0.2.4

The local Windows check passed 302 tests and Ruff. The installer lifecycle
check covered setup, update, uninstall, and data preservation. The portable
ZIP contained the notices and source manifest and omitted Qt Virtual Keyboard.
The release source collection verified all 23 archive hashes.

On Windows 11 with an NVIDIA RTX 5080, Fun-ASR, Nemotron and Parakeet loaded
with the updated runtime locks and produced finalized text in both delivery
modes using the [Japanese pronunciation sample](https://commons.wikimedia.org/wiki/File:Ja-LessonIntroKonPron-practice1.ogg).
This replay checked inference and caption delivery. It did not measure
transcription accuracy or exercise physical audio capture.

## Windows checks · v0.2.3

The Windows release workflow for v0.2.3 passed 301 tests and Ruff, built the installer and portable ZIP, and verified
setup, upgrade, uninstall, and user-data preservation. Translation tests cover
HTTP with API keys over a LAN, the warning shown by the app, profile-specific
model discovery, and switching prompt profiles during a session. Overlay tests
cover clearing both immediate and delayed captions when Live stops.

The v0.2.3 installer reported `NotSigned`. Consult `signature-status.txt` and
`SHA256SUMS.txt` in the [current release](https://github.com/soprice/KOEHA/releases/latest)
for signature status and package integrity.

## Initial runtime replay · 2026-11-05

Validated on Windows 11 x64 with an NVIDIA RTX 5080, 2026-11-05.

- 26 automated tests passed: audio stop, segmentation, queue pressure, decoder
  failure, file pacing, download integrity, model readiness, translation ordering,
  Unicode exports, navigation, settings, caption outlines, color selection and persistence.
- Real inference passed for all four models in both sentence and chunk mode, with
  a 7.224-second Japanese speech sample replayed at normal speed. Sentence mode
  delivered 5–6 previews and one final line; chunk mode delivered two final lines.
- Both Python runtimes reported Torch/torchaudio `2.11.0+cu128` with CUDA available.
- A wheel installed into a separate environment opened the UI from an empty working
  directory. Packaged logos, icons and inference locks were present.
- Native Windows UI captures covered all six pages in English and Thai, plus narrow
  window layouts. The overlay, navigation and transcript layouts were also exercised
  by UI tests.
- Idle WASAPI loopback capture stopped when requested without an incoming buffer.

Archived machine-readable results: [runtime](validation/runtime.json) and
[environment](validation/environment.json). The environment snapshot records
19 tests for that capture.

## Caption appearance · 2026-11-06

Seven additional checks cover rendered outline pixels, invalid color input,
cancelled color selection, settings compatibility, multilingual wrapping, autosave
and reopening, and consistent preset/reset behavior in preview and floating captions.
The application was visually inspected on Windows, including a custom HEX text
color reflected in the preview and a saved appearance status. English, Thai and
narrow-window screenshots were inspected. The installed wheel was checked separately
for the appearance editor and packaged indicator artwork.

This is a functional check, not an accuracy benchmark or a prolonged live-session
test. External translation APIs were checked using deterministic HTTP fixtures;
no paid API call was made. Physical microphone speech and device hot-plug were
outside that run's coverage. Application audio was added after this snapshot.

## Windows desktop and engine maintenance · 2026-11-06

The windowed PyInstaller build includes the UI dependencies, icons, standalone uv,
worker scripts and runtime locks. Its executable is checked from an unrelated working
directory using the screenshot option. The per-user installer script is syntax checked.
The installed-program and desktop shortcut actions remain user initiated.

Settings categories are rendered in English and Thai at normal and narrow window sizes.
Read-only checks against existing local assets passed for Silero VAD (1 file),
llama.cpp (53 files), and Transformers (24,008 package files plus framework imports).
Selective repair is tested with missing files and damaged-package fixtures; those checks
do not download model weights or reinstall the user's healthy runtimes.

The Whisper generation path is checked offline using a small randomly initialized
Whisper network in the existing inference runtime. Its supported decoding calls and
language selection pass without downloading pretrained weights. This is not a speech
accuracy test for the full Large v3 or Turbo checkpoints.

## Interface snapshot · 2026-11-07

Ruff and all 106 automated tests passed on Windows. The README captures show Live
and Overlay in English and Thai, all six Models entries, and the System prompts
editor. The Live and Overlay captures use sample captions and a demonstration
translation profile.

## Build and verification commands

```powershell
./scripts/check.ps1
uv sync --locked --extra dev --extra desktop
uv run --no-sync python scripts/build_desktop.py
uv run --no-sync python scripts/check_desktop.py
Get-AuthenticodeSignature -LiteralPath dist/KOEHA-Setup.exe
Get-FileHash -Algorithm SHA256 -LiteralPath dist/KOEHA-Setup.exe,dist/KOEHA-Windows-x64.zip
uv run python scripts/validate_runtime.py speech.wav --models all --realtime --report runtime-report.json
```

The runtime report records the sample hash and timings without bundling recordings
or recognized text. Models and native runtimes are downloaded separately.
