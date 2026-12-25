<p align="center">
  <img src="docs/images/koeha.svg" alt="KOEHA logo" width="96" height="96">
</p>

<h1 align="center">KOEHA</h1>

<p align="center">
  <strong>Live Speech &amp; Translation Studio</strong><br>
  <em>Every voice, understood.</em>
</p>

<p align="center">
  Turn system audio and microphone speech into live transcripts,<br>
  translated dialogue, and floating subtitles in one desktop workspace.
</p>

<p align="center">
  <img src="docs/images/compatibility.svg" alt="Windows 11 x64 · Python 3.12–3.13 · Local ASR · MIT license" width="480" height="28">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#features">Features</a> &nbsp;·&nbsp;
  <a href="#recognition-models">Models</a> &nbsp;·&nbsp;
  <a href="#screenshots">Screenshots</a> &nbsp;·&nbsp;
  <a href="#development">Development</a>
</p>

<p align="center">
  <img src="docs/images/live.png" alt="KOEHA Obsidian Linear Live workspace showing pipeline ribbon, VRAM telemetry, and live captions in Japanese and English" width="1100">
</p>

## Features

| | What you can do |
| :--- | :--- |
| **Obsidian Linear workspace** | Responsive dark studio with collapsible slim rail (`Ctrl+B`), single-line **Pipeline Ribbon** + collapsible **Configure** drawer, live **GPU VRAM telemetry** popover, and **`Ctrl+K` Command Palette**. |
| **Live transcription** | Capture system playback, a running desktop application, or a microphone and recognize speech locally across **22 spoken languages** (plus auto-detect). |
| **Two delivery modes** | See revisable text in Live Preview or output completed segments in Finalized Chunks. |
| **Music/Vocal separation** | Opt-in singing mode isolates vocals with Kim Vocal 2 (shared PyTorch CUDA FP16 with ONNX DirectML/CPU fallback). |
| **Built-in & API translation** | Translate into **23 target languages** locally out of the box with built-in Gemma 4 E4B/E2B or Qwen 3.5 4B (`llama.cpp` CUDA/Vulkan, thinking off, VRAM freed on Stop), or save profiles for LM Studio, Ollama, and OpenAI-compatible APIs. |
| **Scalable Prompt Library** | Manage dozens of custom translation styles in a searchable Master-Detail library with **★ Pinned** favorites, duplicate, scene context, glossary, and a live **Quick Prompt Picker** right on the Pipeline Ribbon. |
| **FloaSub floating subtitles** | Show finalized subtitles and live drafts in Smart Dual, or select an ordered or instant single-slot flow. Customize the appearance of the movable overlay. |
| **Master-Detail Sessions** | Search local transcript history, read bilingual captions side by side, and export TXT, JSON, SRT, or VTT in one click. |
| **4 transcript layouts & EN/TH UI** | Switch between **Side by side**, **Stacked**, **Original only**, and **Focus Stage** (prominent live line + dimmed history), in English or Thai. |

Speech recognition runs on your computer after model setup. Translation is optional:
the default **Built-in Local (KOEHA)** profile keeps translation 100% local via a managed
`llama.cpp` server, or you can point a connection profile at LM Studio, Ollama, or any
remote OpenAI-compatible API.

## Quick start

### Windows desktop application

Get the installer or portable ZIP from [GitHub Releases](https://github.com/soprice/KOEHA/releases).
See the [third-party notices](docs/THIRD_PARTY_NOTICES.md) for bundled libraries and corresponding sources.

The desktop bundle runs through **KOEHA.exe**, with no separate Python or uv
installation needed to open the app. Keep its `_internal` folder beside the executable.
Double-click **Install-KOEHA.bat** in the extracted bundle to install for your Windows
account and add desktop and Start menu shortcuts. Settings, models, profiles and
history remain in `%LOCALAPPDATA%\KOEHA` when the application is updated.
Uninstall from Windows Settings or run `Uninstall-KOEHA.exe` from the installed
folder. Models, runtimes, settings and history are kept unless you select them
for removal.

To build the bundle from source, run `./scripts/build_desktop.ps1`. It produces
`dist/KOEHA/KOEHA.exe`, `dist/KOEHA-Windows-x64.zip`, and `dist/KOEHA-Setup.exe`. Model weights and inference
engines are not bundled; downloads start only after an explicit action in the app.

### Update the Windows app

Install a build with the updater once if you use v0.2.6 or earlier. Starting
with 0.2.7rc1, the Windows app checks the latest stable
[KOEHA release](https://github.com/soprice/KOEHA/releases/latest) on startup
and every six hours. Open **Settings → General → App updates** to check now,
read release notes or turn off automatic checks. The check sends no recordings,
captions, model names or credentials.

When **Update to …** appears in the top bar, save any edits, stop Live and
wait for model setup to finish. Click the button and confirm. KOEHA downloads
the installer, checks its size and SHA-256 against GitHub, then updates the
existing folder and reopens the app. You can cancel the download. Models,
settings and history stay in place. Source runs support manual checks only.

### Run from source

Use **Windows 11 x64**, **Python 3.12 or 3.13**, and **uv**.
The first model setup needs internet access and several gigabytes of free space.

```powershell
git clone https://github.com/soprice/KOEHA.git
cd KOEHA
uv sync --locked
uv run koeha
```

You can also double-click **[Start-KOEHA.bat](Start-KOEHA.bat)** to launch the studio
immediately without leaving a console window open (dependencies sync automatically on
first run; pass `--sync` to force `uv sync --locked` or `--console` to view logs).

### Download a model

Open **Models**, choose a speech recognition model (and optionally a built-in local
translation model), and click **Download**. KOEHA downloads the weights and installs the
required runtime only after you click. Opening the app, selecting a model, or starting
Live never downloads a missing model automatically—if a selected built-in model is not
installed yet, KOEHA prompts and offers a one-click **Go to Models** button to jump
straight to its download card. Wait for **Ready** before starting. Recognition models are
listed alphabetically in **Models** and filtered to ready installed models in the Live
selector.

**Cohere Transcribe 2 and Nano** require a Python environment with CrispASR for
GGUF inference. The standard Transformers installation omits CrispASR. Set
`KOEHA_COHERE_PYTHON` to the Python executable in that environment before opening
KOEHA. Source checkouts also recognize a local `.venv-cohere` environment.
The CUDA run in [Validation](docs/VALIDATION.md) used CrispASR `0.8.57+cuda`.

### Start a session

1. In **Live**, click **Configure** (or any chip on the **Pipeline Ribbon**) to choose a capture source and spoken language (22 languages + Auto detect). With **Application audio**,
   choose a running desktop app in **Audio Input** and use **Refresh apps** after opening new apps.
   This captures audio from the app and its child processes, including audio from browser
   tabs in that process tree. When Edge reports playing or paused media to Windows Media
   Controls, its title appears next to **Microsoft Edge** in the picker. Application audio
   requires Windows build 20348 or later.
2. Select **Live Preview** or **Finalized Chunks**. Adjust timing under **Settings → Recognition**.
3. To translate, choose one of the **23 target languages** in **Live → Configure → Translation**. Fresh installs default to
   **Built-in Local (KOEHA)** (Gemma 4 E4B, or switch to Qwen 3.5 4B / Gemma 4 E2B for 6 GB GPUs); or
   create external profiles in **Settings → Translation API** and click **Load models**.
   Click the AI/style chip on the Pipeline Ribbon (or **Quick pick**) to search and switch translation styles instantly.
4. Click **Start Live**. Switch transcript layouts (**Side by side**, **Stacked**, **Original only**, or **Focus Stage**), use **Floating captions** to open the overlay, and browse **Sessions** to search and export saved transcripts.

Keyboard shortcuts:
- `Ctrl+Enter` — Start or stop live transcription
- `Ctrl+K` — Open the **Command Palette** (start/stop, switch Speech ↔ Music/Vocal, toggle overlay, jump pages, or switch any prompt style)
- `Ctrl+B` — Collapse or expand the navigation rail

### Recognition profiles and continuous playback

In **Live → Setup → Recognition**, choose **Speech (dialogue)** (default) or **Music/Vocal (singing)**. Music/Vocal uses **Kim Vocal 2** (UVR MDX-Net) to separate singing vocals from background music before ASR. On NVIDIA GPUs with Python ASR workers (Cohere / Whisper), Kim Vocal 2 runs on **PyTorch CUDA FP16** (with FP32 BatchNorm) inside the shared CUDA worker process—reducing VRAM overhead by over 1 GiB compared to a separate DirectML session—while falling back cleanly to ONNX Runtime DirectML/CPU (or a lightweight vocal bandpass EQ if offline). System-audio loopback finalizes an active caption when playback pauses, even if the device stops delivering audio; on resume a new caption begins. In sentence mode, the effective hard ceiling remains **6 seconds** (shorter saved limits still apply) with **300 ms** context overlap to protect words at boundaries. Music/Vocal is opt-in and may still produce captions on strong instrumental passages; compare both profiles for your audio.

## Delivery modes

| Mode | While speech arrives | When output becomes final |
| :--- | :--- | :--- |
| **Live Preview** | Revisable previews show the growing utterance. | At a speech pause or the maximum sentence length. |
| **Finalized Chunks** | Audio accumulates into a bounded segment. | At the configured chunk length or a speech pause. |

Both modes work with every recognition model below. They use buffered audio
windows; they do not retain native model encoder caches between windows.

## Settings and engine repair

Settings has separate **General**, **Recognition**, **Translation API**, **Translation prompts**, **Sessions**,
**Engines & Frameworks**, and **Hardware** categories. In narrow windows the category
menu becomes a selector above the content.

In **Settings → Engines & Frameworks**, use **Check** to inspect an installed engine
without downloading anything. The report names missing, damaged or mismatched
packages and files. Python engines are checked against pinned package versions and
the hashes in their installed file records; `llama.cpp · CUDA` (auto-selected CUDA 13.4
or 12.4 for built-in translation) and `llama.cpp · Vulkan` are checked against their
pinned runtime archives. Full checks can take several minutes and can be cancelled.

Use **Repair** after reviewing the results. Repair checks again, replaces only the
affected Python packages or native files, and checks the result. If a runtime is
absent, **Download** installs that runtime without downloading model weights. A
missing native verification archive is fetched only during an explicit repair.
Maintenance is blocked while a transcription session is running. Engines found
to be damaged cannot be used until repaired or checked successfully again.

**Hardware** shows CPU, RAM, NVIDIA GPU/VRAM/driver when detected, and free storage.
It reports actual system information; each inference engine chooses GPU acceleration
automatically.

## Translation connections

Fresh installs start with the **Built-in Local (KOEHA)** profile ready to select. In
**Settings → Translation API**, you can also click **New profile**, give it a name,
and choose an external provider. KOEHA fills in the local server URL; you can change it
for a server on another computer.

| Provider | Default base URL | Notes |
| :--- | :--- | :--- |
| **Built-in Local (KOEHA)** *(default)* | Managed automatically (`127.0.0.1`, ephemeral port) | Starts a local `llama.cpp` server (CUDA primary, Vulkan fallback) in parallel with ASR, disables thinking (`--reasoning off --reasoning-budget 0`), omits unused `mmproj` weights, pre-warms the system prompt, and terminates on **Stop** to release GPU VRAM immediately. |
| LM Studio | `http://127.0.0.1:1234/v1` | Start the LM Studio server, then click **Load models**. |
| Ollama | `http://127.0.0.1:11434/v1` | Start Ollama and pull a chat model, then click **Load models**. |
| OpenAI-compatible API | Your server's compatible API base URL | Works with local or remote OpenAI-compatible endpoints. |

Start the server and load or download a chat model, then click **Load models**.
Choose a model from the list or type its exact ID. Enter an API key if your server
requires authentication, then click **Save profile**. Choose the connection profile
and target language in **Live** before starting. Profiles can be renamed, edited
or deleted; edits are saved with **Save profile** or **Save settings**.

Profiles keep the provider, URL and model between launches. Each profile has its
own API key in Windows Credential Manager, including profiles sharing one URL;
keys are never written to the settings JSON. Existing connection settings become
the **Default** profile, and its existing key is carried over when you first save.

Set **Temperature** and **Top P** in the connection profile. Lower either field to
**Server default** to let the server choose its value. Saved changes apply when
you start a new session.

> [!NOTE]
> **HTTP and HTTPS for translation**
>
> - **HTTP on the same computer** works with an optional API key via `localhost`, `127.0.0.1`, or `[::1]`.
> - **HTTP to another computer**, including LM Studio across a LAN, works with or without an API key. KOEHA displays a warning because any key and translation text travel unencrypted. The warning appears in **Translation API** and in **Live** when translation is enabled.
> - **HTTPS** encrypts the connection and supports API keys.

Both local services use their OpenAI-compatible endpoints. See the
[LM Studio server documentation](https://lmstudio.ai/docs/developer/openai-compat/models)
and [Ollama compatibility documentation](https://docs.ollama.com/api/openai-compatibility)
for server setup. Loading the model list checks access to the server; a successful
translation also requires a chat-capable model.

## Translation prompt profiles

Click the AI/style chip on the Live **Pipeline Ribbon** (or **Quick pick** inside **Configure**) to open the searchable **Quick Prompt Picker**—pinned favorites (`★`) appear first so switching among dozens of custom profiles stays effortless during a live stream.

Click **Manage**, or open **Settings → Translation prompts**, to open the **Master-Detail Prompt Library**: search profiles by name/context/glossary, pin favorites (`★`), create, **Duplicate**, rename, edit, delete, and save profiles. Five built-in styles (**Default**, **Natural dialogue**, **Faithful translation**, **Concise subtitles**, and **Karaoke & lyrics**) are included and editable like any other profile. Click `{source_language}` or `{target_language}` variable chips to insert placeholders directly at the cursor.

Prompt profiles are saved independently from connection profiles. **Save translation
prompts** saves the profiles and active selection. Unsaved edits are retained when
switching between profiles.

Use `{target_language}` and `{source_language}` inside a prompt for the languages
selected in Live. Other braces, including literal JSON, remain unchanged. If a prompt
omits `{target_language}`, the selected output language is appended automatically.
Scene context gives the model background for the dialogue. The glossary lists
preferred translations for names and terms, one `original = translation` pair per line.
Both are optional. KOEHA appends the selected profile's context and glossary to its
system prompt and sends the result as the API's `system` message. Each request
sends up to four earlier finalized subtitles in the source language as reference.
The final `user` message contains the subtitle to translate. Choose **Translation
style** during a Live session to apply it to new translation requests. Requests
already submitted keep their original style. Final translation requests run one at
a time in submission order. Optional draft translations run separately so live
previews can update while the final queue is busy.

## Caption appearance

Use **Overlay → Playback → Subtitle flow** to choose how floating captions update.
**Smart Dual** displays finalized subtitles in the main panel and ongoing speech in
a separate live strip. **Committed Only** displays finalized captions in order.
**Live Single** shows live and finalized captions in one slot. Use **Wait for
translation**, **Minimum reading time**, **Sync delay**, and **Auto-hide on silence**
to tune playback. When the wait expires, the original can appear while translation
is pending, and the translation can update the caption while it remains visible.

Open **Overlay** to adjust the text and see each change in the preview:

- Choose a font and size, with separate colors for original dialogue and translation.
- Enable **Text outline**, then set each line's outline color and its thickness.
- Customize the background color, opacity, border color, border thickness, and corner radius.
- Start with **Soft Glass**, **Solid**, or **Minimal**, or use **Reset appearance** to restore the defaults.

Click a color swatch to open the picker, or enter a HEX color directly. Appearance
changes apply to the floating captions immediately and are saved automatically.
See the [FloaSub guide](docs/FLOASUB.md) and the [caption appearance guide](docs/CAPTION_STYLE.md).

## Recognition models

| Model | Runtime | Download size | Language notes |
| :--- | :--- | :---: | :--- |
| **Cohere Transcribe 2 · 2B** | CrispASR CUDA GGUF (`Q8_0`) | 2.31 GB | 14 languages including `ja`, `en`, `ko`, `zh`, `vi`, plus automatic detection. |
| **Cohere Transcribe 2 Nano · 450M** | CrispASR CUDA GGUF (`Q8_0`) | 0.50 GB | Lightweight 14-language model ideal for 6 GB GPUs. |
| **Qwen3 ASR · 1.7B** | Local `llama.cpp` Vulkan runtime | 2.52 GB | Multilingual; select the spoken language or automatic detection. |
| **Whisper Large v3** | Isolated Transformers · PyTorch CUDA | 3.09 GB + runtime | Multilingual with CUDA Graph acceleration and anti-hallucination guard. |
| **Whisper Large v3 Turbo** | Isolated Transformers · PyTorch CUDA | 1.62 GB + runtime | Faster Whisper variant with CUDA Graph acceleration. |

## Built-in local translation models

| Model | Runtime | Download size | Typical VRAM | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Gemma 4 E4B · Uncensored Q4_K_M** *(default)* | `llama.cpp` CUDA / Vulkan fallback | 5.34 GB | ~3.4 GiB | Text-only GGUF (no `mmproj`), thinking disabled, PLE kept in system RAM; fits ≤ 8 GB total GPU VRAM alongside Cohere 2B + shared CUDA FP16 Kim Vocal 2. |
| **Gemma 4 E2B · Uncensored Q4_K_P (6 GB GPU)** | `llama.cpp` CUDA / Vulkan fallback | 3.45 GB | ~2.0 GiB | Compact uncensored variant tailored for 6 GB GPUs (e.g. RTX 2060 / 3060 Laptop / 4050 Laptop). |
| **Qwen 3.5 4B · Uncensored Q4_K_M (6 GB GPU)** | `llama.cpp` CUDA / Vulkan fallback | 2.71 GB | ~2.8 GiB | Lightweight Apache-2.0 dense 4B uncensored GGUF (no `mmproj`), thinking disabled; strong multilingual and Asian-language translation with a smaller download footprint. |

Model downloads use pinned revisions and SHA256 verification. Python inference
environments are separate from the desktop environment. Built-in translation prefers
NVIDIA CUDA (`llama.cpp · CUDA` 13.4/12.4 with `q8_0` KV cache) and falls back to
Vulkan (`f16` KV cache) on non-CUDA GPUs.

The Whisper entries use [Large v3](https://huggingface.co/openai/whisper-large-v3)
and [Large v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo). Each
download includes only one checkpoint format. Both work with Live Preview and
Finalized Chunks; translation uses the selected translation connection profile.

See **[validation results](docs/VALIDATION.md)** for the tested environment,
real-model checks, and the limits of that validation.

> [!NOTE]
> **Notes on singing & musical audio**
>
> - **Vocal separation is built in for Music/Vocal mode** – Kim Vocal 2 (UVR MDX-Net) isolates singing vocals before ASR, significantly improving lyric clarity over loud accompaniment.
> - **Singing still differs from normal speech** – Extreme vibrato, pitch glides, sustained notes, or overlapping chorus vocals can still reduce ASR accuracy compared to spoken dialogue, and strong instrumental solos may occasionally trigger captions.
> - **Hardware tip** – Pairing **Cohere Transcribe 2** + **Music/Vocal (shared CUDA FP16 Kim Vocal 2)** + **Built-in Gemma 4 E4B** uses ~6.4–6.8 GiB of model VRAM (~7.6–7.9 GiB total GPU memory) and releases all VRAM when you click **Stop**. On 6 GB GPUs, switch to **Gemma 4 E2B** and/or **Cohere Transcribe 2 Nano**.

## Screenshots

<details open>
<summary><strong>Explore Focus Stage, Command Palette, Models, Prompt Library, Sessions, Overlay Studio, and Thai UI</strong></summary>

### Focus Stage (Music / Vocal & Live Lyrics)

![KOEHA Focus Stage view highlighting the active live caption with dimmed history](docs/images/live-focus-stage.png)

### Command Palette (`Ctrl+K`)

![KOEHA Ctrl+K Command Palette for quick actions and prompt switching](docs/images/command-palette.png)

### Model manager

![KOEHA Models page listing all five local recognition models and two built-in Gemma 4 translation models](docs/images/models.png)

### Master-Detail Prompt Library

![KOEHA Translation prompts Master-Detail library with search, pinned favorites, variable chips, and glossary](docs/images/system-prompts.png)

### Master-Detail Sessions

![KOEHA Sessions page with search, bilingual transcript reader, and one-click export](docs/images/sessions.png)

### Caption appearance (Overlay Studio)

![KOEHA Overlay Studio with live preview canvas and appearance controls](docs/images/overlay-studio.png)

### Thai interface

![KOEHA Live workspace in Thai with Configure drawer open and sample captions in Japanese and Thai](docs/images/live-th.png)

![KOEHA Overlay Studio controls in Thai](docs/images/overlay-studio-th.png)

</details>

## Data & preferences

| Data | Storage |
| :--- | :--- |
| Settings, models, runtimes, and session history | `%LOCALAPPDATA%/KOEHA` |
| Translation API keys | Operating system credential store |
| Custom application data directory | Set `KOEHA_DATA_DIR` before launching |

Change the interface language in **Settings**, save, and restart KOEHA to apply it.

## Command line

Prepare a model or transcribe a file without opening the desktop:

```powershell
uv run koeha --prepare cohere-transcribe-2
uv run koeha --prepare gemma-4-e4b-uncensored-hauhaucs-aggressive
uv run koeha --transcribe sample.wav --mode chunk --output captions.srt
```

## Development

Install the development tools and run the complete check:

```powershell
uv sync --locked --extra dev
./scripts/check.ps1
```

To exercise real inference in both delivery modes, provide a short Japanese speech sample:

```powershell
uv run python scripts/validate_runtime.py speech.wav --models all --realtime --report runtime-report.json
```

| Reference | Contents |
| :--- | :--- |
| [Architecture](docs/ARCHITECTURE.md) | Module ownership, audio queues, model runtimes, and persistence. |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Installer warnings, missing captions, runtime setup, translation, and GPU checks. |
| [Contributing](CONTRIBUTING.md) | Development workflow, tests, design rules, and pull request checklist. |
| [Security](SECURITY.md) | Vulnerability reporting, data handling, download integrity, and signing status. |
| [Validation](docs/VALIDATION.md) | Automated checks, model replay results, and standalone package validation. |
| [License](LICENSE) | MIT license for the application. Models and dependencies retain their respective licenses. |
| [Model licenses](docs/MODEL_LICENSES.md) | Publisher terms for the pinned model downloads. |

---

<p align="center">
  <strong>KOEHA</strong><br>
  <em>Every voice, understood.</em>
</p>
