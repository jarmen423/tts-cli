#!/usr/bin/env python3
"""
Unified TTS / Hugging Face Space CLI.

Backends:
  mistral              — Mistral Voxtral API (voice_id or ref_audio cloning)
  voices               — List saved Mistral voices (voice library)
  voice-create         — Create a saved Mistral voice from sample audio
  elevenlabs           — ElevenLabs API (voice_id TTS)
  elevenlabs-models    — List ElevenLabs TTS models
  elevenlabs-voices    — List ElevenLabs voices
  elevenlabs-voice-create — Create an ElevenLabs voice from sample audio(s)
  voice-sample         — Preview / sample a voice from any provider (Mistral or ElevenLabs)
  gemini               — Google Gemini TTS API (single-speaker, 30 prebuilt voices)
  gemini-multi         — Google Gemini TTS API (multi-speaker, up to 2 speakers)
  fish                 — Fish Audio API (s2.1-pro-free, 83 languages; voice_id optional)
  neutts               — NeuTTS Air (local on-device Q4 GGUF via llama-cpp-python; voice clone from ref + ref_text)
  omnivoice            — Hugging Face OmniVoice demo (/_clone_fn), e.g. k2-fsa/OmniVoice or gubernac/OmniVoice
  voxcpm               — openbmb/VoxCPM-Demo (/generate)
  space                — call any Gradio Space by name + API + JSON args
  inspect              — print Gradio API routes for a Space

Env: MISTRAL_API_KEY, ELEVENLABS_API_KEY, GEMINI_API_KEY, FISH_API_KEY, HF_TOKEN (recommended for private or rate-limited Spaces).
TAGS_LLM_PROVIDER selects the LLM backend for --generate-tags (mistral | kimi | kilocode | openclaw | custom).
TAGS_LLM_MODEL can override the default LLM (mistral-small-latest) used for --generate-tags with the mistral provider.
TAGS_LLM_CMD is used when TAGS_LLM_PROVIDER=custom.

Omit -t/-T and voice source on mistral/omnivoice/voxcpm (with only -o) for tkinter: text dialog,
then mistral shows saved voices (API) or reference file; HF backends show reference file only.

The voice-sample command lets you audition voices interactively.  Omit --voice-id
to open a picker with a "Play Sample" button.  The same button is also available
in the voice pickers shown by the mistral and elevenlabs commands when no
--voice-id is supplied.

Audio playback uses pygame.mixer when available (pip install pygame) for the
smoothest in-picker experience; falls back to the OS default media player otherwise.

Note: https://huggingface.co/spaces/mistralai/voxtral-tts-demo uses Gradio Login (OAuth).
Use `mistral` here instead of that Space for unattended CLI use.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# env & optional GUI file picker
# ---------------------------------------------------------------------------


def load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def pick_audio_file(title: str = "Select reference audio") -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        print("tkinter not available; use --ref PATH", file=sys.stderr)
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title=title,
        filetypes=[
            ("Audio", "*.wav *.mp3 *.flac *.ogg *.m4a"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return path if path else None


def pick_audio_files(title: str = "Select reference audio(s)") -> list[str]:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        print("tkinter not available; use --sample PATH", file=sys.stderr)
        return []
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    paths = filedialog.askopenfilenames(
        title=title,
        filetypes=[
            ("Audio", "*.wav *.mp3 *.flac *.ogg *.m4a"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return list(paths)


def run_cli_llm(cmd: list[str], prompt: str, timeout: int = 120) -> str:
    """Run a headless CLI LLM and return stdout."""
    import subprocess

    result = subprocess.run(
        cmd,
        input=prompt.encode("utf-8"),
        capture_output=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise SystemExit(f"LLM CLI failed (exit {result.returncode}): {stderr[:500]}")
    out = result.stdout.decode("utf-8", errors="replace").strip()
    if not out:
        raise SystemExit("LLM CLI returned empty output.")
    return out


def parse_kilocode_jsonl(raw: str) -> str:
    """Extract text from kilo run --format json JSONL output."""
    texts: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") == "text":
            part = obj.get("part", {})
            t = part.get("text") if isinstance(part, dict) else None
            if t:
                texts.append(t)
    if not texts:
        raise SystemExit("Could not extract text from Kilocode JSON output.")
    return "".join(texts).strip()


def parse_openclaw_json(raw: str) -> str:
    """Extract text from openclaw infer model run --json output."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Could not parse OpenClaw JSON output: {exc}")
    outputs = obj.get("outputs", [])
    if not outputs:
        raise SystemExit("OpenClaw JSON output contained no outputs.")
    # outputs may be strings or objects with a text field
    texts: list[str] = []
    for o in outputs:
        if isinstance(o, str):
            texts.append(o)
        elif isinstance(o, dict):
            t = o.get("text") or o.get("content") or o.get("result")
            if t:
                texts.append(str(t))
    if not texts:
        raise SystemExit("Could not extract text from OpenClaw JSON outputs.")
    return "\n".join(texts).strip()


def generate_audio_tags(text: str, provider: str | None = None) -> str:
    """Enhance text with audio tags using an LLM (API or headless CLI)."""
    prompt_path = Path("AUDIO_TAGS_LLM_PROMPT.md")
    if not prompt_path.is_file():
        raise SystemExit(f"Prompt file not found: {prompt_path}")

    system_prompt = prompt_path.read_text(encoding="utf-8")
    full_prompt = f"{system_prompt}\n\nInput:\n{text}"

    provider = (provider or os.environ.get("TAGS_LLM_PROVIDER", "mistral")).lower().strip()

    if provider == "mistral":
        key = os.environ.get("MISTRAL_API_KEY")
        if not key:
            raise SystemExit("Set MISTRAL_API_KEY to use mistral tags provider.")
        client = mistral_client(key)
        model = os.environ.get("TAGS_LLM_MODEL", "mistral-small-latest")
        response = client.chat.complete(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
        )
        choice = response.choices[0]
        content = getattr(choice.message, "content", None) if choice else None
        if not content:
            raise SystemExit("LLM returned empty content for audio tags.")
        return content.strip()

    if provider == "kimi":
        # https://moonshotai.github.io/kimi-cli/en/customization/print-mode.html
        out = run_cli_llm(
            ["kimi", "--quiet", "--input-format", "text"],
            full_prompt,
        )
        return out

    if provider == "kilocode":
        # https://kilo.org.cn/docs/cli
        out = run_cli_llm(
            ["kilo", "run", "--format", "json", full_prompt],
        )
        return parse_kilocode_jsonl(out)

    if provider == "openclaw":
        # https://docs.openclaw.ai/cli/infer
        out = run_cli_llm(
            ["openclaw", "infer", "model", "run", "--prompt", full_prompt, "--json"],
        )
        return parse_openclaw_json(out)

    if provider == "custom":
        custom_cmd = os.environ.get("TAGS_LLM_CMD")
        if not custom_cmd:
            raise SystemExit("Set TAGS_LLM_CMD for custom tags provider.")
        if "{prompt}" in custom_cmd:
            import shlex

            cmd = shlex.split(custom_cmd.replace("{prompt}", full_prompt))
            return run_cli_llm(cmd, full_prompt)
        # No placeholder: pass prompt via stdin
        import shlex

        cmd = shlex.split(custom_cmd)
        return run_cli_llm(cmd, full_prompt)

    raise SystemExit(f"Unknown tags LLM provider: {provider}")


def pick_text_dialog(title: str = "Text to synthesize") -> str:
    """Multiline text entry with optional load-from-file; raises SystemExit on cancel."""
    try:
        import tkinter as tk
        from tkinter import filedialog, scrolledtext
    except ImportError as e:
        raise SystemExit(
            "tkinter is required for interactive text entry. "
            "Install a Python build with tkinter or pass -t / -T / --no-gui."
        ) from e

    root = tk.Tk()
    root.title(title)
    root.geometry("720x480")
    root.minsize(480, 320)
    root.grid_columnconfigure(0, weight=1)
    root.grid_rowconfigure(0, weight=1)

    body = tk.Frame(root, padx=10, pady=10)
    body.grid(row=0, column=0, sticky="nsew")
    body.grid_columnconfigure(0, weight=1)
    body.grid_rowconfigure(1, weight=1)

    hint = tk.Label(
        body,
        text=(
            "Type or paste text below, or use “Load text file…”. "
            "Click OK or press Ctrl+Enter to submit."
        ),
        anchor="w",
        justify=tk.LEFT,
        wraplength=680,
    )
    hint.grid(row=0, column=0, sticky="ew", pady=(0, 8))

    # Fixed height so the button row cannot be pushed off-screen (pack expand bug).
    txt = scrolledtext.ScrolledText(
        body,
        wrap=tk.WORD,
        font=("Segoe UI", 11),
        height=14,
        width=72,
    )
    txt.grid(row=1, column=0, sticky="nsew")

    btn_row = tk.Frame(body)
    btn_row.grid(row=2, column=0, sticky="ew", pady=(10, 0))
    btn_row.grid_columnconfigure(0, weight=1)

    def load_file() -> None:
        path = filedialog.askopenfilename(
            parent=root,
            title="Select a text file",
            filetypes=[
                ("Text", "*.txt *.md *.markdown"),
                ("All files", "*.*"),
            ],
        )
        if path:
            content = Path(path).read_text(encoding="utf-8")
            txt.delete("1.0", tk.END)
            txt.insert("1.0", content)

    cancelled = {"v": False}

    def do_cancel() -> None:
        cancelled["v"] = True
        root.quit()

    def do_ok() -> None:
        root.quit()

    def on_ctrl_enter(_event: Any) -> str:
        do_ok()
        return "break"

    tk.Button(btn_row, text="Load text file…", command=load_file).pack(
        side=tk.LEFT, padx=(0, 8)
    )
    tk.Button(btn_row, text="Cancel", command=do_cancel).pack(side=tk.RIGHT)
    ok_btn = tk.Button(btn_row, text="OK", command=do_ok, width=10, default=tk.ACTIVE)
    ok_btn.pack(side=tk.RIGHT, padx=(0, 8))

    txt.bind("<Control-Return>", on_ctrl_enter)
    txt.bind("<Control-KP_Enter>", on_ctrl_enter)

    root.protocol("WM_DELETE_WINDOW", do_cancel)
    root.attributes("-topmost", True)
    root.bind("<Escape>", lambda _e: do_cancel())
    txt.focus_set()
    root.mainloop()

    try:
        content = txt.get("1.0", tk.END).strip()
    except tk.TclError:
        content = ""
    root.destroy()

    if cancelled["v"]:
        raise SystemExit("Text dialog cancelled.")
    if not content:
        raise SystemExit("No text entered.")
    return content


def resolve_ref(
    ref: str | None,
    pick: bool,
    need_ref: bool,
    label: str,
    *,
    interactive: bool = True,
) -> str | None:
    if ref:
        p = Path(ref).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"Reference file not found: {p}")
        return str(p)
    if not need_ref:
        return None
    if pick or interactive:
        chosen = pick_audio_file(label)
        if not chosen:
            raise SystemExit("No reference audio selected.")
        return chosen
    raise SystemExit("Provide --ref PATH (or omit --no-gui to pick interactively).")


def read_text_arg(
    text: str | None,
    text_file: str | None,
    *,
    interactive: bool = True,
) -> str:
    if text_file:
        return Path(text_file).read_text(encoding="utf-8")
    if text is not None:
        if text == "-":
            return sys.stdin.read()
        return text
    if interactive:
        return pick_text_dialog()
    raise SystemExit("Provide --text / -t or --text-file / -T, or omit them for the text dialog.")


def read_tts_text(ns: argparse.Namespace) -> str:
    """Resolve text from flags, stdin (-), or interactive dialog unless --no-gui."""
    no_gui = getattr(ns, "no_gui", False)
    return read_text_arg(ns.text, ns.text_file, interactive=not no_gui)


def resolve_tts_ref(ns: argparse.Namespace, need_ref: bool, label: str) -> str | None:
    """Reference path from --ref, or interactive picker when cloning (unless --no-gui)."""
    no_gui = getattr(ns, "no_gui", False)
    pick = getattr(ns, "pick_ref", False)
    interactive = bool(need_ref and (pick or not no_gui))
    return resolve_ref(
        ns.ref,
        pick,
        need_ref,
        label,
        interactive=interactive,
    )


def fetch_mistral_voice_items(client: Any) -> list[Any]:
    """All saved voices from Mistral (paginated)."""
    page_size = 50
    offset = 0
    collected: list[Any] = []
    while True:
        page = client.audio.voices.list(limit=page_size, offset=offset)
        items = list(page.items or [])
        collected.extend(items)
        if not items:
            break
        total = getattr(page, "total", None)
        if total is not None and offset + len(items) >= total:
            break
        if len(items) < page_size:
            break
        offset += len(items)
    return collected


def pick_mistral_voice_or_reference(client: Any) -> tuple[str, str]:
    """Tk dialog: choose a saved voice id OR a reference audio path. Returns ("voice_id", id) or ("ref", path)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as e:
        raise SystemExit(
            "tkinter is required for the voice picker. Use --voice-id / --ref or install tkinter."
        ) from e

    err_msg: str | None = None
    try:
        voice_rows = fetch_mistral_voice_items(client)
    except Exception as exc:
        voice_rows = []
        err_msg = str(exc)

    result: dict[str, str | None] = {"kind": None, "value": None}

    root = tk.Tk()
    root.title("Voice source — Mistral")
    root.geometry("560x360")
    root.minsize(440, 280)

    body = tk.Frame(root, padx=10, pady=10)
    body.pack(fill=tk.BOTH, expand=True)

    tk.Label(
        body,
        text="Choose a saved voice from your account, or use a reference audio file for cloning.",
        wraplength=520,
        justify=tk.LEFT,
    ).pack(anchor="w", pady=(0, 8))

    if err_msg:
        tk.Label(
            body,
            text=f"Could not load saved voices: {err_msg}\nYou can still pick a reference file.",
            fg="#a30",
            wraplength=520,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 6))

    list_fr = tk.Frame(body)
    list_fr.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

    scroll = tk.Scrollbar(list_fr)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)

    lb = tk.Listbox(
        list_fr,
        height=10,
        font=("Segoe UI", 10),
        selectmode=tk.SINGLE,
        yscrollcommand=scroll.set,
        activestyle="dotbox",
    )
    lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scroll.config(command=lb.yview)

    ids: list[str] = []
    for v in voice_rows:
        vid = getattr(v, "id", "") or ""
        name = getattr(v, "name", "?")
        langs = getattr(v, "languages", None) or []
        lang_s = ", ".join(langs) if langs else ""
        line = f"{name}  —  {vid}"
        if lang_s:
            line = f"{line}  ({lang_s})"
        lb.insert(tk.END, line)
        ids.append(vid)

    btn_row = tk.Frame(body)
    btn_row.pack(fill=tk.X)

    status_var = tk.StringVar(value="")
    tk.Label(body, textvariable=status_var, anchor="w", fg="#555").pack(
        anchor="w", pady=(0, 4)
    )

    _playing = {"active": False}

    def _finish_sample(msg: str = "") -> None:
        _playing["active"] = False
        status_var.set(msg)
        play_btn.config(text="Play Sample")
        play_btn.config(state=tk.NORMAL if ids else tk.DISABLED)

    def play_sample() -> None:
        sel = lb.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if not (0 <= idx < len(ids) and ids[idx]):
            return

        if _playing["active"]:
            stop_audio_playback()
            _finish_sample()
            return

        _playing["active"] = True
        play_btn.config(text="Stop")
        status_var.set("Generating sample…")

        def _worker() -> None:
            try:
                path = _get_voice_sample_path(
                    "mistral", client, ids[idx], sample_text=_DEFAULT_SAMPLE_TEXT
                )
                if not path or not _playing["active"]:
                    root.after(
                        0, lambda: _finish_sample("No preview available" if not path else "")
                    )
                    return
                root.after(0, lambda: status_var.set("Playing…"))
                _play_audio_sync(path)
                if _playing["active"]:
                    root.after(0, lambda: _finish_sample())
            except Exception as exc:
                root.after(0, lambda: _finish_sample(f"Error: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def use_selected_voice() -> None:
        stop_audio_playback()
        _playing["active"] = False
        sel = lb.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(ids) and ids[idx]:
            result["kind"] = "voice_id"
            result["value"] = ids[idx]
            root.quit()

    def use_reference_file() -> None:
        stop_audio_playback()
        _playing["active"] = False
        path = filedialog.askopenfilename(
            parent=root,
            title="Reference audio for cloning",
            filetypes=[
                ("Audio", "*.wav *.mp3 *.flac *.ogg *.m4a"),
                ("All files", "*.*"),
            ],
        )
        if path:
            result["kind"] = "ref"
            result["value"] = path
            root.quit()

    def on_double(_evt: Any) -> None:
        use_selected_voice()

    lb.bind("<Double-Button-1>", on_double)

    tk.Button(
        btn_row,
        text="Use selected voice",
        command=use_selected_voice,
        state=tk.NORMAL if ids else tk.DISABLED,
    ).pack(side=tk.LEFT, padx=(0, 8))

    play_btn = tk.Button(
        btn_row,
        text="Play Sample",
        command=play_sample,
        state=tk.NORMAL if ids else tk.DISABLED,
    )
    play_btn.pack(side=tk.LEFT, padx=(0, 8))

    tk.Button(
        btn_row,
        text="Reference audio file…",
        command=use_reference_file,
    ).pack(side=tk.LEFT, padx=(0, 8))

    cancelled = {"v": False}

    def do_cancel() -> None:
        stop_audio_playback()
        _playing["active"] = False
        cancelled["v"] = True
        root.quit()

    tk.Button(btn_row, text="Cancel", command=do_cancel).pack(side=tk.RIGHT)
    root.protocol("WM_DELETE_WINDOW", do_cancel)
    root.attributes("-topmost", True)

    if ids:
        lb.selection_set(0)
        lb.activate(0)

    root.mainloop()
    root.destroy()

    if cancelled["v"] or result["kind"] is None or result["value"] is None:
        raise SystemExit("Voice source dialog cancelled.")
    return (result["kind"], result["value"])


# ---------------------------------------------------------------------------
# audio output
# ---------------------------------------------------------------------------


def save_gradio_audio(result: Any, output: Path) -> None:
    """Persist Gradio Audio output (filepath, (sr, ndarray), or nested)."""
    if result is None:
        raise SystemExit("Model returned no audio.")

    if isinstance(result, (list, tuple)) and len(result) == 1:
        result = result[0]

    if isinstance(result, str) and Path(result).is_file():
        shutil.copy(result, output)
        return

    if isinstance(result, (list, tuple)) and len(result) == 2:
        sr, data = result
        import numpy as np

        arr = np.asarray(data)
        if arr.dtype != np.int16:
            arr = np.clip(arr, -1.0, 1.0)
            arr = (arr * 32767.0).astype(np.int16)
        output.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(arr.tobytes())
        return

    raise SystemExit(f"Unexpected audio payload type: {type(result)!r}")


# ---------------------------------------------------------------------------
# Audio playback helpers (for voice sampling)
# ---------------------------------------------------------------------------


_DEFAULT_SAMPLE_TEXT = (
    "Hello! This is a sample of this voice. "
    "The quick brown fox jumps over the lazy dog."
)


def _play_audio_sync(path: str) -> None:
    """Play an audio file synchronously, blocking until playback finishes.

    Tries pygame.mixer first (best UX, works for wav/mp3/ogg), then
    falls back to platform-specific system calls.  Designed to run inside
    a daemon thread so the caller is not blocked when wrapped by
    ``play_audio_file``.

    Key Technologies/APIs:
        pygame.mixer.music — cross-format non-blocking audio playback.
        os.startfile — Windows shell execute fallback (opens default player).
    """
    # pygame.mixer — best experience: in-process, no extra window
    try:
        import pygame.mixer

        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            import time

            time.sleep(0.1)
        pygame.mixer.music.unload()
        return
    except (ImportError, Exception):
        pass

    # Fallback: open with the OS default media player (non-blocking on Windows)
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            import subprocess

            subprocess.call(["open", path])
        else:
            import subprocess

            subprocess.call(["xdg-open", path])
    except Exception:
        print(
            f"Cannot play {path}. Install pygame for in-app playback: pip install pygame",
            file=sys.stderr,
        )


def play_audio_file(path: str) -> None:
    """Play *path* in a background daemon thread (non-blocking wrapper).

    Use ``_play_audio_sync`` directly when you need to wait for playback
    to finish (e.g. inside a worker thread that manages UI state).
    """
    threading.Thread(target=_play_audio_sync, args=(path,), daemon=True).start()


def stop_audio_playback() -> None:
    """Best-effort stop of any in-progress pygame.mixer playback."""
    try:
        import pygame.mixer

        if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
    except (ImportError, Exception):
        pass


def _get_voice_sample_path(
    provider: str,
    client: Any,
    voice_id: str,
    voice_obj: Any = None,
    sample_text: str = _DEFAULT_SAMPLE_TEXT,
) -> str | None:
    """Fetch or generate a short audio sample for *voice_id*.

    For ElevenLabs, downloads the voice's ``preview_url`` (mp3).
    For Mistral, generates a short TTS clip via the Voxtral API (wav).
    For Gemini, generates a short TTS clip via the Gemini API (wav).
    Returns the path to a temporary audio file, or ``None`` when no
    preview is available.

    Args:
        provider: ``"elevenlabs"``, ``"mistral"``, or ``"gemini"``.
        client: The provider SDK client (unused for ElevenLabs preview download
            and Gemini which creates its own client).
        voice_id: The voice identifier to sample (voice name for Gemini).
        voice_obj: The raw voice object from the provider API (needed for
            ElevenLabs to read ``preview_url``).
        sample_text: Text to synthesize for Mistral/Gemini previews.

    Returns:
        Absolute path to a temporary audio file, or ``None``.

    Key Technologies/APIs:
        ElevenLabs voice.preview_url — direct-link mp3 preview.
        Mistral client.audio.speech.complete — on-the-fly sample generation.
        google.genai.Client — Gemini API client for TTS sample generation.
    """
    if provider == "elevenlabs":
        preview_url = getattr(voice_obj, "preview_url", None) if voice_obj else None
        if not preview_url:
            return None
        fd, path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        urllib.request.urlretrieve(preview_url, path)
        return path

    if provider == "mistral":
        response = client.audio.speech.complete(
            model="voxtral-mini-tts-2603",
            input=sample_text,
            voice_id=voice_id,
            response_format="wav",
        )
        raw = response.audio_data
        if isinstance(raw, str):
            raw = base64.b64decode(raw)
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        Path(path).write_bytes(raw)
        return path

    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            return None
        try:
            from google import genai
            from google.genai import types

            gemini_client = genai.Client(api_key=key)
            response = gemini_client.models.generate_content(
                model="gemini-2.5-flash-preview-tts",
                contents=sample_text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=voice_id,
                            )
                        )
                    ),
                ),
            )
            data = response.candidates[0].content.parts[0].inline_data.data
            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            _gemini_write_wav(path, data)
            return path
        except Exception:
            return None

    return None


# ---------------------------------------------------------------------------
# Mistral Voxtral API
# ---------------------------------------------------------------------------


def mistral_client(api_key: str):
    """mistralai 1.x: `from mistralai import Mistral`; 2.x: `mistralai.client`."""
    try:
        from mistralai import Mistral
    except ImportError:
        from mistralai.client import Mistral

    return Mistral(api_key=api_key)


def cmd_mistral(ns: argparse.Namespace) -> None:
    key = os.environ.get("MISTRAL_API_KEY")
    if not key:
        raise SystemExit("Set MISTRAL_API_KEY in the environment or .env")

    text = read_tts_text(ns)
    client = mistral_client(key)

    voice_id: str | None = ns.voice_id
    ref_path: str | None = None

    if voice_id is None and ns.ref:
        p = Path(ns.ref).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"Reference file not found: {p}")
        ref_path = str(p)

    if voice_id is None and ref_path is None:
        if ns.no_gui:
            raise SystemExit(
                "Provide --voice-id or --ref, or omit --no-gui for the text/voice pickers."
            )
        if ns.pick_ref:
            chosen = pick_audio_file("reference audio")
            if not chosen:
                raise SystemExit("No reference audio selected.")
            ref_path = chosen
        else:
            kind, val = pick_mistral_voice_or_reference(client)
            if kind == "voice_id":
                voice_id = val
            else:
                ref_path = val

    kwargs: dict[str, Any] = {
        "model": ns.model,
        "input": text,
        "response_format": ns.format,
    }
    if voice_id:
        kwargs["voice_id"] = voice_id
    elif ref_path:
        b64 = base64.b64encode(Path(ref_path).read_bytes()).decode()
        kwargs["ref_audio"] = b64
    else:
        raise SystemExit("Provide --voice-id or --ref (or use the interactive pickers).")

    response = client.audio.speech.complete(**kwargs)
    raw = response.audio_data
    if isinstance(raw, str):
        out = base64.b64decode(raw)
    else:
        out = raw
    Path(ns.output).write_bytes(out)
    print(ns.output)


def cmd_voices(ns: argparse.Namespace) -> None:
    """List saved voices via Mistral audio.voices.list (paginated)."""
    key = os.environ.get("MISTRAL_API_KEY")
    if not key:
        raise SystemExit("Set MISTRAL_API_KEY in the environment or .env")

    client = mistral_client(key)
    page_size = max(1, min(ns.page_size, 100))
    offset = max(0, ns.offset)
    collected: list[Any] = []

    while True:
        page = client.audio.voices.list(limit=page_size, offset=offset)
        items = list(page.items or [])
        collected.extend(items)
        if not items:
            break
        total = getattr(page, "total", None)
        if total is not None and offset + len(items) >= total:
            break
        if len(items) < page_size:
            break
        offset += len(items)

    if ns.json:
        rows = []
        for v in collected:
            rows.append(
                {
                    "id": getattr(v, "id", None),
                    "name": getattr(v, "name", None),
                    "languages": getattr(v, "languages", None),
                    "gender": getattr(v, "gender", None),
                    "slug": getattr(v, "slug", None),
                    "created_at": str(getattr(v, "created_at", "") or ""),
                }
            )
        print(json.dumps(rows, indent=2))
        return

    if not collected:
        print("No saved voices.", file=sys.stderr)
        return

    print("voice_id\tname\tlanguages")
    for v in collected:
        vid = getattr(v, "id", "?")
        name = getattr(v, "name", "?")
        langs = getattr(v, "languages", None) or []
        lang_s = ", ".join(langs) if langs else "—"
        print(f"{vid}\t{name}\t{lang_s}")


def pick_string_dialog(title: str, prompt: str) -> str:
    """Single-line name entry; raises SystemExit on cancel/empty."""
    try:
        import tkinter as tk
        from tkinter import simpledialog
    except ImportError as e:
        raise SystemExit(
            "tkinter is required for this dialog. Pass --name on the command line."
        ) from e
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    s = simpledialog.askstring(title, prompt, parent=root)
    root.destroy()
    if not s or not str(s).strip():
        raise SystemExit("No name entered.")
    return str(s).strip()


def cmd_voice_create(ns: argparse.Namespace) -> None:
    """Create a reusable Mistral voice from a base64-encoded sample (audio.voices.create)."""
    key = os.environ.get("MISTRAL_API_KEY")
    if not key:
        raise SystemExit("Set MISTRAL_API_KEY in the environment or .env")

    name = ns.name
    if not name and not ns.no_gui:
        name = pick_string_dialog("New voice", "Name for this voice:")
    if not name:
        raise SystemExit("Provide --name / -n, or omit --no-gui for a name dialog.")

    sample_path: str | None = ns.sample
    if not sample_path:
        if ns.pick_sample or not ns.no_gui:
            sample_path = pick_audio_file("Select sample audio for the new voice")
        else:
            raise SystemExit("Provide --sample / -s or --pick-sample (or omit --no-gui).")
    if not sample_path:
        raise SystemExit("No sample audio selected.")

    p = Path(sample_path).expanduser().resolve()
    if not p.is_file():
        raise SystemExit(f"Sample file not found: {p}")

    sample_b64 = base64.b64encode(p.read_bytes()).decode()
    sample_filename = ns.sample_filename or p.name

    client = mistral_client(key)
    create_kw: dict[str, Any] = {
        "name": name,
        "sample_audio": sample_b64,
        "sample_filename": sample_filename,
    }
    if ns.languages:
        langs = [x.strip() for x in ns.languages.split(",") if x.strip()]
        if langs:
            create_kw["languages"] = langs
    if ns.slug:
        create_kw["slug"] = ns.slug
    if ns.gender:
        create_kw["gender"] = ns.gender
    if ns.age is not None:
        create_kw["age"] = ns.age
    if ns.tags:
        create_kw["tags"] = [x.strip() for x in ns.tags.split(",") if x.strip()]
    if ns.color:
        create_kw["color"] = ns.color
    if ns.retention_notice is not None:
        create_kw["retention_notice"] = ns.retention_notice

    voice = client.audio.voices.create(**create_kw)

    if ns.json:
        out = {
            "id": getattr(voice, "id", None),
            "name": getattr(voice, "name", None),
            "languages": getattr(voice, "languages", None),
            "gender": getattr(voice, "gender", None),
            "slug": getattr(voice, "slug", None),
            "created_at": str(getattr(voice, "created_at", "") or ""),
        }
        print(json.dumps(out, indent=2))
    else:
        vid = getattr(voice, "id", None)
        vname = getattr(voice, "name", None)
        print(f"Created voice id: {vid}")
        print(f"Name: {vname}")
        print("Use with: python tts_cli.py mistral -t \"...\" -o out.wav --voice-id " f"{vid}")


# ---------------------------------------------------------------------------
# ElevenLabs API
# ---------------------------------------------------------------------------


def elevenlabs_client(api_key: str):
    from elevenlabs import ElevenLabs
    return ElevenLabs(api_key=api_key)


def pick_elevenlabs_model(client: Any) -> str:
    """Tk dialog: choose a model from ElevenLabs account. Returns model_id."""
    try:
        import tkinter as tk
    except ImportError as e:
        raise SystemExit(
            "tkinter is required for the model picker. Use --model or install tkinter."
        ) from e

    err_msg: str | None = None
    try:
        models = client.models.list()
        model_rows = [m for m in models if getattr(m, "can_do_text_to_speech", False)]
    except Exception as exc:
        model_rows = []
        err_msg = str(exc)

    result: dict[str, str | None] = {"model_id": None}

    root = tk.Tk()
    root.title("Model — ElevenLabs")
    root.geometry("560x360")
    root.minsize(440, 280)

    body = tk.Frame(root, padx=10, pady=10)
    body.pack(fill=tk.BOTH, expand=True)

    tk.Label(
        body,
        text="Choose a model for text-to-speech.",
        wraplength=520,
        justify=tk.LEFT,
    ).pack(anchor="w", pady=(0, 8))

    if err_msg:
        tk.Label(
            body,
            text=f"Could not load models: {err_msg}",
            fg="#a30",
            wraplength=520,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 6))

    list_fr = tk.Frame(body)
    list_fr.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

    scroll = tk.Scrollbar(list_fr)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)

    lb = tk.Listbox(
        list_fr,
        height=10,
        font=("Segoe UI", 10),
        selectmode=tk.SINGLE,
        yscrollcommand=scroll.set,
        activestyle="dotbox",
    )
    lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scroll.config(command=lb.yview)

    ids: list[str] = []
    for m in model_rows:
        mid = getattr(m, "model_id", "") or ""
        name = getattr(m, "name", "?")
        desc = getattr(m, "description", "") or ""
        line = f"{name}  —  {mid}"
        if desc:
            line = f"{line}  ({desc})"
        lb.insert(tk.END, line)
        ids.append(mid)

    btn_row = tk.Frame(body)
    btn_row.pack(fill=tk.X)

    def use_selected_model() -> None:
        sel = lb.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(ids) and ids[idx]:
            result["model_id"] = ids[idx]
            root.quit()

    def on_double(_evt: Any) -> None:
        use_selected_model()

    lb.bind("<Double-Button-1>", on_double)

    tk.Button(
        btn_row,
        text="Use selected model",
        command=use_selected_model,
        state=tk.NORMAL if ids else tk.DISABLED,
    ).pack(side=tk.LEFT, padx=(0, 8))

    cancelled = {"v": False}

    def do_cancel() -> None:
        cancelled["v"] = True
        root.quit()

    tk.Button(btn_row, text="Cancel", command=do_cancel).pack(side=tk.RIGHT)
    root.protocol("WM_DELETE_WINDOW", do_cancel)
    root.attributes("-topmost", True)

    if ids:
        lb.selection_set(0)
        lb.activate(0)

    root.mainloop()
    root.destroy()

    if cancelled["v"] or result["model_id"] is None:
        raise SystemExit("Model picker cancelled.")
    return result["model_id"]


def pick_elevenlabs_voice(client: Any) -> str:
    """Tk dialog: choose a voice from ElevenLabs account. Returns voice_id."""
    try:
        import tkinter as tk
    except ImportError as e:
        raise SystemExit(
            "tkinter is required for the voice picker. Use --voice-id or install tkinter."
        ) from e

    err_msg: str | None = None
    try:
        voices_resp = client.voices.get_all()
        voice_rows = list(voices_resp.voices or [])
    except Exception as exc:
        voice_rows = []
        err_msg = str(exc)

    result: dict[str, str | None] = {"voice_id": None}

    root = tk.Tk()
    root.title("Voice source — ElevenLabs")
    root.geometry("560x360")
    root.minsize(440, 280)

    body = tk.Frame(root, padx=10, pady=10)
    body.pack(fill=tk.BOTH, expand=True)

    tk.Label(
        body,
        text="Choose a voice from your ElevenLabs account.",
        wraplength=520,
        justify=tk.LEFT,
    ).pack(anchor="w", pady=(0, 8))

    if err_msg:
        tk.Label(
            body,
            text=f"Could not load voices: {err_msg}",
            fg="#a30",
            wraplength=520,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 6))

    list_fr = tk.Frame(body)
    list_fr.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

    scroll = tk.Scrollbar(list_fr)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)

    lb = tk.Listbox(
        list_fr,
        height=10,
        font=("Segoe UI", 10),
        selectmode=tk.SINGLE,
        yscrollcommand=scroll.set,
        activestyle="dotbox",
    )
    lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scroll.config(command=lb.yview)

    ids: list[str] = []
    for v in voice_rows:
        vid = getattr(v, "voice_id", "") or ""
        name = getattr(v, "name", "?")
        category = getattr(v, "category", "") or ""
        line = f"{name}  —  {vid}"
        if category:
            line = f"{line}  ({category})"
        lb.insert(tk.END, line)
        ids.append(vid)

    btn_row = tk.Frame(body)
    btn_row.pack(fill=tk.X)

    status_var = tk.StringVar(value="")
    tk.Label(body, textvariable=status_var, anchor="w", fg="#555").pack(
        anchor="w", pady=(0, 4)
    )

    _playing = {"active": False}

    def _finish_sample(msg: str = "") -> None:
        _playing["active"] = False
        status_var.set(msg)
        play_btn.config(text="Play Sample")
        play_btn.config(state=tk.NORMAL if ids else tk.DISABLED)

    def play_sample() -> None:
        sel = lb.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if not (0 <= idx < len(ids) and ids[idx]):
            return

        if _playing["active"]:
            stop_audio_playback()
            _finish_sample()
            return

        voice_obj = voice_rows[idx] if idx < len(voice_rows) else None
        _playing["active"] = True
        play_btn.config(text="Stop")
        status_var.set("Loading sample…")

        def _worker() -> None:
            try:
                path = _get_voice_sample_path(
                    "elevenlabs", client, ids[idx], voice_obj=voice_obj
                )
                if not path or not _playing["active"]:
                    root.after(
                        0,
                        lambda: _finish_sample(
                            "No preview available" if not path else ""
                        ),
                    )
                    return
                root.after(0, lambda: status_var.set("Playing…"))
                _play_audio_sync(path)
                if _playing["active"]:
                    root.after(0, lambda: _finish_sample())
            except Exception as exc:
                root.after(0, lambda: _finish_sample(f"Error: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def use_selected_voice() -> None:
        stop_audio_playback()
        _playing["active"] = False
        sel = lb.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(ids) and ids[idx]:
            result["voice_id"] = ids[idx]
            root.quit()

    def on_double(_evt: Any) -> None:
        use_selected_voice()

    lb.bind("<Double-Button-1>", on_double)

    tk.Button(
        btn_row,
        text="Use selected voice",
        command=use_selected_voice,
        state=tk.NORMAL if ids else tk.DISABLED,
    ).pack(side=tk.LEFT, padx=(0, 8))

    play_btn = tk.Button(
        btn_row,
        text="Play Sample",
        command=play_sample,
        state=tk.NORMAL if ids else tk.DISABLED,
    )
    play_btn.pack(side=tk.LEFT, padx=(0, 8))

    cancelled = {"v": False}

    def do_cancel() -> None:
        stop_audio_playback()
        _playing["active"] = False
        cancelled["v"] = True
        root.quit()

    tk.Button(btn_row, text="Cancel", command=do_cancel).pack(side=tk.RIGHT)
    root.protocol("WM_DELETE_WINDOW", do_cancel)
    root.attributes("-topmost", True)

    if ids:
        lb.selection_set(0)
        lb.activate(0)

    root.mainloop()
    root.destroy()

    if cancelled["v"] or result["voice_id"] is None:
        raise SystemExit("Voice picker cancelled.")
    return result["voice_id"]


def _chunk_text(text: str, max_chars: int = 4500) -> list[str]:
    """Split *text* into chunks no larger than *max_chars*.

    Prefers to break at sentence boundaries; if a single sentence exceeds the
    limit it is split at word boundaries instead.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        # A single sentence can itself be too long (e.g. a huge list).
        if len(sent) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            words = sent.split()
            for word in words:
                if current and len(current) + 1 + len(word) > max_chars:
                    chunks.append(current.strip())
                    current = word
                else:
                    current = f"{current} {word}" if current else word
            continue

        if current and len(current) + 1 + len(sent) > max_chars:
            chunks.append(current.strip())
            current = sent
        else:
            current = f"{current} {sent}" if current else sent

    if current:
        chunks.append(current.strip())

    return chunks


def cmd_elevenlabs(ns: argparse.Namespace) -> None:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise SystemExit("Set ELEVENLABS_API_KEY in the environment or .env")

    text = read_tts_text(ns)
    client = elevenlabs_client(key)

    voice_id: str | None = ns.voice_id
    if voice_id is None:
        if ns.no_gui:
            raise SystemExit(
                "Provide --voice-id, or omit --no-gui for the voice picker."
            )
        voice_id = pick_elevenlabs_voice(client)

    model_id: str = ns.model
    if ns.pick_model:
        if ns.no_gui:
            raise SystemExit("Provide --model, or omit --no-gui for the model picker.")
        model_id = pick_elevenlabs_model(client)

    if ns.generate_tags:
        text = generate_audio_tags(text, provider=ns.tags_llm_provider)
        print("--- Enhanced text with audio tags ---")
        print(text)
        print("-------------------------------------")

    from elevenlabs.types import VoiceSettings

    voice_settings = None
    if any(
        x is not None
        for x in (ns.stability, ns.similarity_boost, ns.style, ns.speaker_boost)
    ):
        voice_settings = VoiceSettings(
            stability=ns.stability,
            similarity_boost=ns.similarity_boost,
            style=ns.style,
            use_speaker_boost=ns.speaker_boost,
        )

    # ElevenLabs enforces a ~5000-character limit per request.
    MAX_CHARS = 4500
    text_chunks = _chunk_text(text, MAX_CHARS)
    audio_parts: list[bytes] = []

    for i, chunk in enumerate(text_chunks, 1):
        if len(text_chunks) > 1:
            print(f"ElevenLabs TTS chunk {i}/{len(text_chunks)} ({len(chunk)} chars)…")
        response = client.text_to_speech.convert(
            voice_id=voice_id,
            text=chunk,
            model_id=model_id,
            output_format=ns.format,
            voice_settings=voice_settings,
        )
        audio_parts.append(b"".join(response))

    audio_bytes = b"".join(audio_parts)
    Path(ns.output).write_bytes(audio_bytes)
    print(ns.output)


def cmd_elevenlabs_voices(ns: argparse.Namespace) -> None:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise SystemExit("Set ELEVENLABS_API_KEY in the environment or .env")

    client = elevenlabs_client(key)
    voices_resp = client.voices.get_all()
    voices = list(voices_resp.voices or [])

    if ns.json:
        rows = []
        for v in voices:
            rows.append(
                {
                    "voice_id": getattr(v, "voice_id", None),
                    "name": getattr(v, "name", None),
                    "category": getattr(v, "category", None),
                    "description": getattr(v, "description", None),
                    "labels": getattr(v, "labels", None),
                }
            )
        print(json.dumps(rows, indent=2))
        return

    if not voices:
        print("No voices.", file=sys.stderr)
        return

    print("voice_id\tname\tcategory\tlabels")
    for v in voices:
        vid = getattr(v, "voice_id", "?")
        name = getattr(v, "name", "?")
        category = getattr(v, "category", "") or "—"
        labels = getattr(v, "labels", None) or {}
        label_s = ", ".join(f"{k}:{v}" for k, v in labels.items()) if labels else "—"
        print(f"{vid}\t{name}\t{category}\t{label_s}")


def cmd_elevenlabs_models(ns: argparse.Namespace) -> None:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise SystemExit("Set ELEVENLABS_API_KEY in the environment or .env")

    client = elevenlabs_client(key)
    models = client.models.list()
    tts_models = [m for m in models if getattr(m, "can_do_text_to_speech", False)]

    if ns.json:
        rows = []
        for m in tts_models:
            rows.append(
                {
                    "model_id": getattr(m, "model_id", None),
                    "name": getattr(m, "name", None),
                    "description": getattr(m, "description", None),
                    "can_use_style": getattr(m, "can_use_style", None),
                    "can_use_speaker_boost": getattr(m, "can_use_speaker_boost", None),
                }
            )
        print(json.dumps(rows, indent=2))
        return

    if not tts_models:
        print("No TTS models.", file=sys.stderr)
        return

    print("model_id\tname\tdescription")
    for m in tts_models:
        mid = getattr(m, "model_id", "?")
        name = getattr(m, "name", "?")
        desc = getattr(m, "description", "") or "—"
        print(f"{mid}\t{name}\t{desc}")


def cmd_elevenlabs_voice_create(ns: argparse.Namespace) -> None:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise SystemExit("Set ELEVENLABS_API_KEY in the environment or .env")

    name = ns.name
    if not name and not ns.no_gui:
        name = pick_string_dialog("New voice", "Name for this voice:")
    if not name:
        raise SystemExit("Provide --name / -n, or omit --no-gui for a name dialog.")

    sample_paths: list[str] = list(ns.sample or [])
    if not sample_paths:
        if ns.pick_sample or not ns.no_gui:
            chosen = pick_audio_files("Select sample audio(s) for the new voice")
            if not chosen:
                raise SystemExit("No sample audio selected.")
            sample_paths = chosen
        else:
            raise SystemExit(
                "Provide --sample / -s or --pick-sample (or omit --no-gui)."
            )

    files = []
    for sp in sample_paths:
        p = Path(sp).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"Sample file not found: {p}")
        files.append(open(p, "rb"))

    try:
        client = elevenlabs_client(key)
        labels = None
        if ns.labels:
            labels = {}
            for part in ns.labels.split(","):
                if ":" in part:
                    k, v = part.split(":", 1)
                    labels[k.strip()] = v.strip()

        create_kw: dict[str, Any] = {
            "name": name,
            "files": files,
        }
        if ns.description:
            create_kw["description"] = ns.description
        if labels:
            create_kw["labels"] = labels

        voice = client.voices.ivc.create(**create_kw)
    finally:
        for f in files:
            f.close()

    if ns.json:
        out = {
            "voice_id": getattr(voice, "voice_id", None),
            "name": getattr(voice, "name", None),
        }
        print(json.dumps(out, indent=2))
    else:
        vid = getattr(voice, "voice_id", None)
        vname = getattr(voice, "name", None)
        print(f"Created voice id: {vid}")
        print(f"Name: {vname}")
        print(
            "Use with: python tts_cli.py elevenlabs -t \"...\" -o out.mp3 --voice-id "
            f"{vid}"
        )


# ---------------------------------------------------------------------------
# Google Gemini TTS API
# ---------------------------------------------------------------------------

# 30 prebuilt voices supported by Gemini TTS models.
# Source: https://ai.google.dev/gemini-api/docs/speech-generation#voices
_GEMINI_VOICES: list[str] = [
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda",
    "Orus", "Aoede", "Callirrhoe", "Autonoe", "Enceladus", "Iapetus",
    "Umbriel", "Algieba", "Despina", "Erinome", "Algenib", "Rasalgethi",
    "Laomedeia", "Achernar", "Alnilam", "Schedar", "Gacrux", "Pulcherrima",
    "Achird", "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
]


def _gemini_tts_client(api_key: str):
    """Create a Google GenAI client for Gemini TTS.

    Args:
        api_key: Google AI / Gemini API key.

    Returns:
        A ``google.genai.Client`` instance.

    Key Technologies/APIs:
        google.genai.Client — the entry point for all Gemini API calls.
    """
    from google import genai

    return genai.Client(api_key=api_key)


def _gemini_write_wav(filename: str, pcm: bytes, channels: int = 1, rate: int = 24000, sample_width: int = 2) -> None:
    """Write raw PCM audio data to a WAV file.

    Gemini TTS returns raw 16-bit signed-LE PCM at 24 kHz mono.
    This helper wraps it in a proper WAV container so players can open it
    directly.

    Args:
        filename: Destination path for the WAV file.
        pcm: Raw PCM audio bytes from the Gemini API.
        channels: Number of audio channels (default 1 = mono).
        rate: Sample rate in Hz (default 24000).
        sample_width: Bytes per sample (default 2 = 16-bit).

    Key Technologies/APIs:
        wave — Python standard library for reading/writing WAV files.
    """
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        wf.writeframes(pcm)


def cmd_gemini(ns: argparse.Namespace) -> None:
    """Generate single-speaker TTS audio via the Google Gemini API.

    Uses ``google.genai.Client.models.generate_content`` with response
    modality set to AUDIO and a ``SpeechConfig`` containing a single
    ``PrebuiltVoiceConfig``.  The model returns raw PCM which is saved
    as a WAV file.

    Args:
        ns: Parsed argparse namespace with text, text_file, output, model,
            voice, and no_gui fields.

    Key Technologies/APIs:
        google.genai.Client — Gemini API client.
        types.GenerateContentConfig — request configuration (modalities, speech).
        types.SpeechConfig / VoiceConfig / PrebuiltVoiceConfig — voice selection.
    """
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in the environment or .env")

    text = read_tts_text(ns)

    if ns.generate_tags:
        text = generate_audio_tags(text, provider=ns.tags_llm_provider)
        print("--- Enhanced text with audio tags ---")
        print(text)
        print("-------------------------------------")

    from google.genai import types

    client = _gemini_tts_client(key)

    response = client.models.generate_content(
        model=ns.model,
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=ns.voice,
                    )
                )
            ),
        ),
    )

    data = response.candidates[0].content.parts[0].inline_data.data
    out = Path(ns.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    _gemini_write_wav(str(out), data)
    print(str(out))


def cmd_gemini_multi(ns: argparse.Namespace) -> None:
    """Generate multi-speaker TTS audio via the Google Gemini API.

    Uses ``MultiSpeakerVoiceConfig`` with up to 2 ``SpeakerVoiceConfig``
    entries.  Speaker names in the config must match the names used in the
    prompt text (e.g. ``Joe: Hello!``).

    Args:
        ns: Parsed argparse namespace with text, text_file, output, model,
            speaker1, voice1, speaker2, voice2, and no_gui fields.

    Key Technologies/APIs:
        google.genai.Client — Gemini API client.
        types.MultiSpeakerVoiceConfig — multi-speaker voice mapping.
        types.SpeakerVoiceConfig — per-speaker voice assignment.
    """
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in the environment or .env")

    text = read_tts_text(ns)

    if ns.generate_tags:
        text = generate_audio_tags(text, provider=ns.tags_llm_provider)
        print("--- Enhanced text with audio tags ---")
        print(text)
        print("-------------------------------------")

    from google.genai import types

    client = _gemini_tts_client(key)

    speaker_voice_configs = [
        types.SpeakerVoiceConfig(
            speaker=ns.speaker1,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=ns.voice1,
                )
            ),
        ),
        types.SpeakerVoiceConfig(
            speaker=ns.speaker2,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=ns.voice2,
                )
            ),
        ),
    ]

    response = client.models.generate_content(
        model=ns.model,
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=speaker_voice_configs,
                )
            ),
        ),
    )

    data = response.candidates[0].content.parts[0].inline_data.data
    out = Path(ns.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    _gemini_write_wav(str(out), data)
    print(str(out))


# ---------------------------------------------------------------------------
# fish — Fish Audio API (s2.1-pro-free)
# ---------------------------------------------------------------------------

_FISH_API_URL = "https://api.fish.audio/v1/tts"


def _fish_tts(
    api_key: str,
    text: str,
    *,
    model: str,
    reference_id: str | None,
    format: str,
    latency: str | None = None,
    chunk_max_chars: int = 500,
) -> bytes:
    """Synthesize speech via the Fish Audio ``/v1/tts`` endpoint.

    Uses the standard library only (``urllib.request``) so Fish Audio needs no
    extra dependency.  The model is passed in the ``model`` header and the voice
    is selected with ``reference_id`` (a model id from fish.audio); omitting it
    falls back to Fish's default voice.  Long inputs are split into chunks and
    the returned audio segments are concatenated, mirroring the ElevenLabs path.

    Args:
        api_key: Fish Audio API key (``FISH_API_KEY``).
        text: Text to synthesize.
        model: Fish model string, e.g. ``s2.1-pro-free`` or ``s2-pro``.
        reference_id: Optional voice/model id from fish.audio.
        format: Output container (``mp3``, ``wav``, ``opus``, ...).
        latency: Optional latency tier (``normal`` or ``balanced``).
        chunk_max_chars: Max characters per request before splitting.

    Returns:
        Concatenated audio bytes in the requested container format.

    Raises:
        RuntimeError: On any non-2xx HTTP response, with the API error body.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "model": model,
    }
    if latency:
        headers["latency"] = latency

    chunks = _chunk_text(text, chunk_max_chars)
    audio_parts: list[bytes] = []

    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            print(f"Fish Audio TTS chunk {i}/{len(chunks)} ({len(chunk)} chars)…")
        body: dict[str, Any] = {"text": chunk, "format": format}
        if reference_id:
            body["reference_id"] = reference_id

        req = urllib.request.Request(
            _FISH_API_URL,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                audio_parts.append(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Fish Audio API error {exc.code} {exc.reason}: {detail}"
            ) from exc

    return b"".join(audio_parts)


def cmd_fish(ns: argparse.Namespace) -> None:
    """Generate TTS audio via the Fish Audio API.

    Calls ``POST https://api.fish.audio/v1/tts`` with the model in the
    ``model`` header.  Defaults to ``s2.1-pro-free`` (free under Fish's Fair
    Use Policy) and the default voice when ``--reference-id`` is omitted.  Any
    voice id copied from a fish.audio model page (e.g.
    ``https://fish.audio/m/<id>``) can be passed via ``--reference-id``.

    Args:
        ns: Parsed argparse namespace with text, text_file, output, model,
            reference_id, format, latency, and no_gui fields.
    """
    key = os.environ.get("FISH_API_KEY")
    if not key:
        raise SystemExit("Set FISH_API_KEY in the environment or .env")

    text = read_tts_text(ns)

    if ns.generate_tags:
        text = generate_audio_tags(text, provider=ns.tags_llm_provider)
        print("--- Enhanced text with audio tags ---")
        print(text)
        print("-------------------------------------")

    audio_bytes = _fish_tts(
        key,
        text,
        model=ns.model,
        reference_id=ns.reference_id,
        format=ns.format,
        latency=ns.latency,
    )

    out = Path(ns.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(audio_bytes)
    print(str(out))


# ---------------------------------------------------------------------------
# neutts — NeuTTS Air (local on-device Q4 GGUF)
# ---------------------------------------------------------------------------

_NEUTTS_DEFAULT_CODEC = "neuphonic/neucodec"


def _neutts(
    text: str,
    *,
    ref_audio: str,
    ref_text: str,
    backbone: str,
    codec: str,
    device: str,
) -> tuple[bytes, int]:
    """Synthesize speech locally with NeuTTS Air (Q4 GGUF via llama-cpp-python).

    NeuTTS is a voice-cloning model: it has no default voice and requires a
    short reference clip together with an exact transcript (the "prompt").
    The backbone GGUF and the NeuCodec decoder are downloaded from Hugging
    Face on first run.  Returns raw 16-bit signed-LE PCM mono suitable for
    ``_gemini_write_wav``.

    Args:
        text: Text to synthesize.
        ref_audio: Path to a reference WAV (3-15s, mono, 16-44kHz).
        ref_text: Verbatim transcript of the reference audio.
        backbone: HF repo of the GGUF backbone, e.g.
            ``neuphonic/neutts-air-q4-gguf``.
        codec: HF repo of the audio codec. Must support ENCODE for reference
            cloning — use ``neuphonic/neucodec`` (torch). The
            ``neuphonic/neucodec-onnx-decoder*`` variants are decode-only and
            will raise at ``encode_reference``.
        device: ``"cpu"`` or ``"cuda"``/``"mps"``.

    Returns:
        ``(pcm_bytes, sample_rate)`` — int16 LE mono PCM and its sample rate.

    Raises:
        SystemExit: If the ``neutts`` package is missing or the system
            ``espeak-ng`` phonemizer is not installed, with an install hint.
    """
    try:
        from neutts import NeuTTS  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "NeuTTS is not installed. Install it (GGUF backbone + ONNX codec "
            "runtimes) with:\n"
            '  pip install "neutts[all]"\n'
            "and install the espeak-ng phonemizer on your system "
            "(brew install espeak / apt install espeak-ng / "
            "choco install espeak-ng). Original error: " + str(exc)
        ) from exc

    try:
        tts = NeuTTS(
            backbone_repo=backbone,
            backbone_device=device,
            codec_repo=codec,
            codec_device=device,
        )
        ref_codes = tts.encode_reference(ref_audio)
        wav = tts.infer(text, ref_codes, ref_text)
    except Exception as exc:
        msg = str(exc).lower()
        if "espeak" in msg or "phonemizer" in msg:
            raise SystemExit(
                "NeuTTS needs the espeak-ng system phonemizer. Install it: "
                "macOS `brew install espeak`, Linux `sudo apt install espeak-ng`, "
                "Windows `choco install espeak-ng` (or the .msi from the espeak-ng "
                "GitHub releases) and make sure it's on your PATH. "
                "Original error: " + str(exc)
            ) from exc
        if "onnxruntime" in msg:
            raise SystemExit(
                "The ONNX codec decoder needs onnxruntime. Install it with:\n"
                '  pip install "neutts[all]"   (or: pip install onnxruntime)'
            ) from exc
        raise

    import numpy as np

    pcm = (np.asarray(wav) * 32767).astype("<i2").tobytes()
    return pcm, int(getattr(tts, "sample_rate", 24000))


def cmd_neutts(ns: argparse.Namespace) -> None:
    """Generate TTS audio locally with NeuTTS Air (voice cloning).

    Loads the GGUF backbone (default ``neuphonic/neutts-air-q4-gguf``) and the
    ONNX NeuCodec decoder, encodes the reference clip, then synthesises ``text``
    in that voice.  Requires the ``neutts`` package (``pip install
    "neutts[llama]"``) and the ``espeak-ng`` system phonemizer.

    Args:
        ns: Parsed argparse namespace with text, text_file, output, ref,
            ref_text, backbone, codec, device, and no_gui fields.
    """
    text = read_tts_text(ns)

    if ns.generate_tags:
        text = generate_audio_tags(text, provider=ns.tags_llm_provider)
        print("--- Enhanced text with audio tags ---")
        print(text)
        print("-------------------------------------")

    ref_path = resolve_tts_ref(ns, True, "reference audio for NeuTTS cloning")
    if not ref_path:
        raise SystemExit("NeuTTS requires --ref (reference audio for cloning)")

    ref_text = ns.ref_text
    if not ref_text:
        raise SystemExit(
            "NeuTTS requires --ref-text (verbatim transcript of the reference audio)"
        )
    # Allow --ref-text to point at a file, matching the upstream example pattern.
    if ref_text.endswith(".txt") and Path(ref_text).is_file():
        ref_text = Path(ref_text).read_text(encoding="utf-8").strip()

    pcm, sample_rate = _neutts(
        text,
        ref_audio=ref_path,
        ref_text=ref_text,
        backbone=ns.backbone,
        codec=ns.codec,
        device=ns.device,
    )

    out = Path(ns.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    _gemini_write_wav(str(out), pcm, channels=1, rate=sample_rate, sample_width=2)
    print(str(out))


# ---------------------------------------------------------------------------
# voice-sample — audition voices before committing
# ---------------------------------------------------------------------------


def _pick_provider_dialog() -> str:
    """Tk dialog to choose between Mistral, ElevenLabs, and Gemini. Returns provider name."""
    try:
        import tkinter as tk
    except ImportError as e:
        raise SystemExit(
            "tkinter is required for the provider picker. Pass --provider explicitly."
        ) from e

    result: dict[str, str | None] = {"provider": None}

    root = tk.Tk()
    root.title("Choose TTS provider")
    root.geometry("420x180")
    root.minsize(380, 150)

    body = tk.Frame(root, padx=16, pady=16)
    body.pack(fill=tk.BOTH, expand=True)

    tk.Label(
        body,
        text="Which provider do you want to audition voices for?",
        wraplength=380,
        justify=tk.LEFT,
    ).pack(anchor="w", pady=(0, 12))

    btn_row = tk.Frame(body)
    btn_row.pack(fill=tk.X)

    def choose(provider: str) -> None:
        result["provider"] = provider
        root.quit()

    tk.Button(btn_row, text="Mistral", width=12, command=lambda: choose("mistral")).pack(
        side=tk.LEFT, padx=(0, 8)
    )
    tk.Button(
        btn_row, text="ElevenLabs", width=12, command=lambda: choose("elevenlabs")
    ).pack(side=tk.LEFT, padx=(0, 8))
    tk.Button(
        btn_row, text="Gemini", width=12, command=lambda: choose("gemini")
    ).pack(side=tk.LEFT)

    cancelled = {"v": False}

    def do_cancel() -> None:
        cancelled["v"] = True
        root.quit()

    root.protocol("WM_DELETE_WINDOW", do_cancel)
    root.attributes("-topmost", True)
    root.bind("<Escape>", lambda _e: do_cancel())

    root.mainloop()
    root.destroy()

    if cancelled["v"] or result["provider"] is None:
        raise SystemExit("Provider picker cancelled.")
    return result["provider"]


def cmd_voice_sample(ns: argparse.Namespace) -> None:
    """Play an audio sample for a specific voice or open a picker with sampling.

    When ``--voice-id`` is omitted, the interactive picker is shown (unless
    ``--no-gui``), allowing the user to audition voices before selecting one.
    When ``--voice-id`` is provided, the sample is fetched/generated and either
    played back or saved to ``--output``.

    Args:
        ns: Parsed argparse namespace with provider, voice_id, text, output,
            no_gui, sample_text, and model fields.

    Key Technologies/APIs:
        ElevenLabs voice.preview_url — pre-recorded mp3 preview per voice.
        Mistral client.audio.speech.complete — on-the-fly sample generation.
        google.genai.Client — Gemini API client for TTS sample generation.
    """
    provider: str | None = ns.provider

    # Resolve provider interactively if not given
    if provider is None:
        if ns.no_gui:
            raise SystemExit("Provide --provider (mistral | elevenlabs | gemini), or omit --no-gui.")
        provider = _pick_provider_dialog()

    provider = provider.lower().strip()
    sample_text: str = ns.sample_text or _DEFAULT_SAMPLE_TEXT

    # ── ElevenLabs ──────────────────────────────────────────────────────────
    if provider == "elevenlabs":
        key = os.environ.get("ELEVENLABS_API_KEY")
        if not key:
            raise SystemExit("Set ELEVENLABS_API_KEY in the environment or .env")
        client = elevenlabs_client(key)

        voice_id: str | None = ns.voice_id
        if voice_id is None:
            if ns.no_gui:
                raise SystemExit(
                    "Provide --voice-id, or omit --no-gui for the voice picker."
                )
            voice_id = pick_elevenlabs_voice(client)

        # Locate the voice object for preview_url
        voices_resp = client.voices.get_all()
        voice_obj = None
        for v in voices_resp.voices or []:
            if getattr(v, "voice_id", None) == voice_id:
                voice_obj = v
                break

        path = _get_voice_sample_path(
            "elevenlabs", client, voice_id, voice_obj=voice_obj
        )
        if path is None:
            raise SystemExit(
                f"Voice {voice_id} has no preview URL. "
                "Try --provider mistral or use a different voice."
            )

        if ns.output:
            shutil.copy(path, ns.output)
            print(ns.output)
        else:
            print(f"Playing sample for ElevenLabs voice {voice_id}…")
            _play_audio_sync(path)
        return

    # ── Mistral ─────────────────────────────────────────────────────────────
    if provider == "mistral":
        key = os.environ.get("MISTRAL_API_KEY")
        if not key:
            raise SystemExit("Set MISTRAL_API_KEY in the environment or .env")
        client = mistral_client(key)

        voice_id = ns.voice_id
        if voice_id is None:
            if ns.no_gui:
                raise SystemExit(
                    "Provide --voice-id, or omit --no-gui for the voice picker."
                )
            kind, val = pick_mistral_voice_or_reference(client)
            if kind != "voice_id":
                raise SystemExit(
                    "voice-sample requires a saved voice. "
                    "Use 'mistral' command directly with --ref for cloning."
                )
            voice_id = val

        path = _get_voice_sample_path(
            "mistral", client, voice_id, sample_text=sample_text
        )
        if path is None:
            raise SystemExit(f"Could not generate sample for voice {voice_id}.")

        if ns.output:
            shutil.copy(path, ns.output)
            print(ns.output)
        else:
            print(f"Playing sample for Mistral voice {voice_id}…")
            _play_audio_sync(path)
        return

    # ── Gemini ──────────────────────────────────────────────────────────────
    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("Set GEMINI_API_KEY in the environment or .env")

        voice_name: str | None = ns.voice_id
        if voice_name is None:
            voice_name = "Kore"

        path = _get_voice_sample_path(
            "gemini", None, voice_name, sample_text=sample_text
        )
        if path is None:
            raise SystemExit(f"Could not generate sample for Gemini voice {voice_name}.")

        if ns.output:
            shutil.copy(path, ns.output)
            print(ns.output)
        else:
            print(f"Playing sample for Gemini voice {voice_name}…")
            _play_audio_sync(path)
        return

    raise SystemExit(f"Unknown provider: {provider}. Use 'mistral', 'elevenlabs', or 'gemini'.")


# ---------------------------------------------------------------------------
# Hugging Face Gradio helpers
# ---------------------------------------------------------------------------


def hf_client(space: str):
    from gradio_client import Client

    token = os.environ.get("HF_TOKEN")
    return Client(space, token=token)


def cmd_omnivoice(ns: argparse.Namespace) -> None:
    text = read_tts_text(ns)
    ref_path = resolve_tts_ref(ns, True, "reference audio for cloning")

    client = hf_client(ns.space)
    result = client.predict(
        text,
        ns.language,
        ref_path,
        ns.ref_text or "",
        ns.instruct or "",
        ns.steps,
        ns.guidance,
        ns.denoise,
        ns.speed,
        ns.duration,
        ns.preprocess,
        ns.postprocess,
        api_name="/_clone_fn",
    )
    out = Path(ns.output)
    save_gradio_audio(result[0] if isinstance(result, (list, tuple)) else result, out)
    print(out)


def cmd_voxcpm(ns: argparse.Namespace) -> None:
    text = read_tts_text(ns)
    ref_path = resolve_tts_ref(ns, True, "reference audio")

    client = hf_client("openbmb/VoxCPM-Demo")
    result = client.predict(
        text,
        ns.control or "",
        ref_path,
        ns.use_prompt_text,
        ns.prompt_text or "",
        float(ns.cfg),
        ns.normalize_text,
        ns.denoise_ref,
        api_name="/generate",
    )
    out = Path(ns.output)
    save_gradio_audio(result, out)
    print(out)


def cmd_space(ns: argparse.Namespace) -> None:
    text = read_text_arg(ns.text, ns.text_file) if ns.text or ns.text_file else None
    ref_path = resolve_ref(ns.ref, ns.pick_ref, False, "reference file")

    if ns.args_json:
        args_list = json.loads(ns.args_json)
    elif ns.args_file:
        args_list = json.loads(Path(ns.args_file).read_text(encoding="utf-8"))
    else:
        args_list = []

    if ns.inject_text is not None and text is not None:
        idx = int(ns.inject_text)
        while len(args_list) <= idx:
            args_list.append(None)
        args_list[idx] = text
    if ns.inject_ref is not None and ref_path:
        idx = int(ns.inject_ref)
        while len(args_list) <= idx:
            args_list.append(None)
        args_list[idx] = ref_path

    if not ns.api_name:
        raise SystemExit("Provide --api-name (use: tts_cli.py inspect <space>)")

    client = hf_client(ns.space)
    result = client.predict(*args_list, api_name=ns.api_name)

    if ns.output:
        out = Path(ns.output)
        if isinstance(result, str) and out.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}:
            save_gradio_audio(result, out)
            print(out)
        elif isinstance(result, (list, tuple)) and result and isinstance(result[0], (str, tuple, list)):
            save_gradio_audio(result[0], out)
            print(out)
        else:
            out.write_text(json.dumps(result, default=str, indent=2), encoding="utf-8")
            print(out)
    else:
        print(json.dumps(result, default=str, indent=2))


def cmd_inspect(ns: argparse.Namespace) -> None:
    from gradio_client import Client

    token = os.environ.get("HF_TOKEN")
    client = Client(ns.space, token=token)
    eps = getattr(client, "endpoints", None)
    if not isinstance(eps, dict):
        raise SystemExit("Could not read API endpoints for this Space.")
    for _k, ep in sorted(eps.items(), key=lambda x: x[0]):
        name = getattr(ep, "api_name", "?")
        print(f"\n=== {name} (fn_index={getattr(ep, 'fn_index', '?')}) ===")
        pi = getattr(ep, "parameters_info", None)
        if pi:
            for i, p in enumerate(pi):
                if not isinstance(p, dict):
                    print(f"  [{i}] {p!r}")
                    continue
                pname = p.get("parameter_name", "?")
                label = str(p.get("label", "") or "")[:72]
                print(f"  [{i}] {pname} — {label}")
    print("\nUse: tts_cli.py space --space ... --api-name <name> --args-json '[...]'")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TTS CLI: Mistral Voxtral API + ElevenLabs API + Google Gemini TTS + Hugging Face Gradio Spaces.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # --- mistral ---
    m = sub.add_parser("mistral", help="Mistral Voxtral API (official)")
    m.add_argument(
        "--text",
        "-t",
        default=None,
        help='Text to synthesize (use - for stdin). Omit with only -o to open a text dialog.',
    )
    m.add_argument("--text-file", "-T", "-i", "--input", "--file", default=None, help="Read text from file (skips text dialog)")
    m.add_argument("--output", "-o", default="out_mistral.wav", help="Output audio path")
    m.add_argument("--model", default="voxtral-mini-tts-2603")
    m.add_argument("--format", "-f", default="wav", choices=["mp3", "wav", "pcm", "flac", "opus"])
    m.add_argument("--voice-id", default=None, help="Saved voice id from Mistral (skips cloning)")
    m.add_argument(
        "--ref",
        default=None,
        help="Reference audio for cloning. Omit to choose a file in a dialog (unless --voice-id).",
    )
    m.add_argument(
        "--pick-ref",
        action="store_true",
        help="Skip saved-voice list; open only the reference audio file picker",
    )
    m.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter dialogs; require -t/-T and --ref (or --voice-id) explicitly",
    )
    m.set_defaults(func=cmd_mistral)

    # --- mistral saved voices ---
    mv = sub.add_parser(
        "voices",
        help="List saved Mistral voices (for use with mistral --voice-id)",
    )
    mv.add_argument(
        "--json",
        action="store_true",
        help="Print JSON array instead of tab-separated lines",
    )
    mv.add_argument(
        "--page-size",
        type=int,
        default=50,
        metavar="N",
        help="Voices per API request when paginating (max 100)",
    )
    mv.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Start listing from this offset (still fetches subsequent pages until done)",
    )
    mv.set_defaults(func=cmd_voices)

    vc = sub.add_parser(
        "voice-create",
        help="Create a saved Mistral voice from sample audio (see Mistral Voices API)",
    )
    vc.add_argument(
        "--name",
        "-n",
        default=None,
        help="Display name for the voice (omit for a dialog unless --no-gui)",
    )
    vc.add_argument(
        "--sample",
        "-s",
        default=None,
        help="Path to sample audio (mp3/wav/…). Omit with --no-gui off to pick a file.",
    )
    vc.add_argument(
        "--pick-sample",
        action="store_true",
        help="Open a file dialog for the sample (skips interactive default if set)",
    )
    vc.add_argument(
        "--sample-filename",
        default=None,
        help="Filename hint for format detection (default: basename of --sample)",
    )
    vc.add_argument(
        "--languages",
        default=None,
        metavar="LIST",
        help='Comma-separated language codes, e.g. "en,fr"',
    )
    vc.add_argument("--slug", default=None, help="Optional URL-friendly slug")
    vc.add_argument("--gender", default=None)
    vc.add_argument("--age", type=int, default=None)
    vc.add_argument(
        "--tags",
        default=None,
        metavar="LIST",
        help="Comma-separated tags",
    )
    vc.add_argument("--color", default=None)
    vc.add_argument(
        "--retention-notice",
        type=int,
        default=None,
        help="Optional; API default is 30 if omitted",
    )
    vc.add_argument(
        "--json",
        action="store_true",
        help="Print created voice metadata as JSON",
    )
    vc.add_argument(
        "--no-gui",
        action="store_true",
        help="Require --name and --sample (no dialogs)",
    )
    vc.set_defaults(func=cmd_voice_create)

    # --- elevenlabs ---
    e = sub.add_parser("elevenlabs", help="ElevenLabs API (official)")
    e.add_argument(
        "--text",
        "-t",
        default=None,
        help='Text to synthesize (use - for stdin). Omit with only -o to open a text dialog.',
    )
    e.add_argument(
        "--text-file", "-T", "-i", "--input", "--file", default=None, help="Read text from file (skips text dialog)"
    )
    e.add_argument("--output", "-o", default="out_elevenlabs.mp3", help="Output audio path")
    e.add_argument("--model", default="eleven_multilingual_v2", help="ElevenLabs model ID")
    e.add_argument(
        "--format",
        "-f",
        default="mp3_44100_128",
        choices=[
            "alaw_8000",
            "mp3_22050_32",
            "mp3_24000_48",
            "mp3_44100_32",
            "mp3_44100_64",
            "mp3_44100_96",
            "mp3_44100_128",
            "mp3_44100_192",
            "opus_48000_32",
            "opus_48000_64",
            "opus_48000_96",
            "opus_48000_128",
            "opus_48000_192",
            "pcm_8000",
            "pcm_16000",
            "pcm_22050",
            "pcm_24000",
            "pcm_32000",
            "pcm_44100",
            "pcm_48000",
            "ulaw_8000",
            "wav_16000",
            "wav_22050",
            "wav_24000",
            "wav_32000",
            "wav_44100",
            "wav_48000",
            "wav_8000",
        ],
        help="Output format (ElevenLabs format string)",
    )
    e.add_argument(
        "--voice-id", default=None, help="Saved voice id from ElevenLabs (skips picker)"
    )
    e.add_argument(
        "--stability",
        type=float,
        default=None,
        help="Voice stability (0-1)",
    )
    e.add_argument(
        "--similarity-boost",
        type=float,
        default=None,
        help="Voice similarity boost (0-1)",
    )
    e.add_argument(
        "--style",
        type=float,
        default=None,
        help="Voice style (0-1)",
    )
    e.add_argument(
        "--speaker-boost",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use speaker boost",
    )
    e.add_argument(
        "--pick-model",
        action="store_true",
        help="Open a dialog to pick an ElevenLabs model (overrides --model)",
    )
    e.add_argument(
        "--generate-tags",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use an LLM to generate audio tags before TTS. Requires AUDIO_TAGS_LLM_PROMPT.md",
    )
    e.add_argument(
        "--tags-llm-provider",
        default=None,
        choices=["mistral", "kimi", "kilocode", "openclaw", "custom"],
        help="LLM provider for --generate-tags (default: TAGS_LLM_PROVIDER env or mistral)",
    )
    e.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter dialogs; require -t/-T and --voice-id explicitly",
    )
    e.set_defaults(func=cmd_elevenlabs)

    # --- elevenlabs models ---
    em = sub.add_parser(
        "elevenlabs-models",
        help="List ElevenLabs TTS models",
    )
    em.add_argument(
        "--json",
        action="store_true",
        help="Print JSON array instead of tab-separated lines",
    )
    em.set_defaults(func=cmd_elevenlabs_models)

    # --- elevenlabs voices ---
    ev = sub.add_parser(
        "elevenlabs-voices",
        help="List ElevenLabs voices (for use with elevenlabs --voice-id)",
    )
    ev.add_argument(
        "--json",
        action="store_true",
        help="Print JSON array instead of tab-separated lines",
    )
    ev.set_defaults(func=cmd_elevenlabs_voices)

    # --- elevenlabs voice create ---
    evc = sub.add_parser(
        "elevenlabs-voice-create",
        help="Create an ElevenLabs voice from sample audio(s)",
    )
    evc.add_argument(
        "--name",
        "-n",
        default=None,
        help="Display name for the voice (omit for a dialog unless --no-gui)",
    )
    evc.add_argument(
        "--sample",
        "-s",
        nargs="+",
        default=None,
        help="Path(s) to sample audio (mp3/wav/…). Omit with --no-gui off to pick file(s).",
    )
    evc.add_argument(
        "--pick-sample",
        action="store_true",
        help="Open a file dialog for the sample(s)",
    )
    evc.add_argument(
        "--description",
        default=None,
        help="Optional voice description",
    )
    evc.add_argument(
        "--labels",
        default=None,
        metavar="LIST",
        help='Comma-separated key:value pairs, e.g. "gender:male,age:young"',
    )
    evc.add_argument(
        "--json",
        action="store_true",
        help="Print created voice metadata as JSON",
    )
    evc.add_argument(
        "--no-gui",
        action="store_true",
        help="Require --name and --sample (no dialogs)",
    )
    evc.set_defaults(func=cmd_elevenlabs_voice_create)

    # --- gemini (single-speaker) ---
    g = sub.add_parser(
        "gemini",
        help="Google Gemini TTS API (single-speaker, 30 prebuilt voices)",
    )
    g.add_argument(
        "--text",
        "-t",
        default=None,
        help='Text to synthesize (use - for stdin). Omit with only -o to open a text dialog.',
    )
    g.add_argument(
        "--text-file", "-T", "-i", "--input", "--file", default=None,
        help="Read text from file (skips text dialog)",
    )
    g.add_argument("--output", "-o", default="out_gemini.wav", help="Output audio path (WAV)")
    g.add_argument(
        "--model",
        default="gemini-2.5-flash-preview-tts",
        help="Gemini TTS model ID",
    )
    g.add_argument(
        "--voice",
        default="Kore",
        choices=_GEMINI_VOICES,
        help="Prebuilt voice name",
    )
    g.add_argument(
        "--generate-tags",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use an LLM to generate audio tags before TTS. Requires AUDIO_TAGS_LLM_PROMPT.md",
    )
    g.add_argument(
        "--tags-llm-provider",
        default=None,
        choices=["mistral", "kimi", "kilocode", "openclaw", "custom"],
        help="LLM provider for --generate-tags (default: TAGS_LLM_PROVIDER env or mistral)",
    )
    g.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter dialogs; require -t/-T explicitly",
    )
    g.set_defaults(func=cmd_gemini)

    # --- gemini-multi (multi-speaker) ---
    gm = sub.add_parser(
        "gemini-multi",
        help="Google Gemini TTS API (multi-speaker, up to 2 speakers)",
    )
    gm.add_argument(
        "--text",
        "-t",
        default=None,
        help='Text to synthesize (use - for stdin). Omit with only -o to open a text dialog.',
    )
    gm.add_argument(
        "--text-file", "-T", "-i", "--input", "--file", default=None,
        help="Read text from file (skips text dialog)",
    )
    gm.add_argument("--output", "-o", default="out_gemini_multi.wav", help="Output audio path (WAV)")
    gm.add_argument(
        "--model",
        default="gemini-2.5-flash-preview-tts",
        help="Gemini TTS model ID",
    )
    gm.add_argument(
        "--speaker1",
        default="Joe",
        help="Name of first speaker (must match the prompt text)",
    )
    gm.add_argument(
        "--voice1",
        default="Kore",
        choices=_GEMINI_VOICES,
        help="Prebuilt voice for first speaker",
    )
    gm.add_argument(
        "--speaker2",
        default="Jane",
        help="Name of second speaker (must match the prompt text)",
    )
    gm.add_argument(
        "--voice2",
        default="Puck",
        choices=_GEMINI_VOICES,
        help="Prebuilt voice for second speaker",
    )
    gm.add_argument(
        "--generate-tags",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use an LLM to generate audio tags before TTS. Requires AUDIO_TAGS_LLM_PROMPT.md",
    )
    gm.add_argument(
        "--tags-llm-provider",
        default=None,
        choices=["mistral", "kimi", "kilocode", "openclaw", "custom"],
        help="LLM provider for --generate-tags (default: TAGS_LLM_PROVIDER env or mistral)",
    )
    gm.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter dialogs; require -t/-T explicitly",
    )
    gm.set_defaults(func=cmd_gemini_multi)

    # --- fish (Fish Audio API) ---
    f = sub.add_parser(
        "fish",
        help="Fish Audio API (s2.1-pro-free, 83 languages; voice optional)",
    )
    f.add_argument(
        "--text",
        "-t",
        default=None,
        help='Text to synthesize (use - for stdin). Omit with only -o to open a text dialog.',
    )
    f.add_argument(
        "--text-file", "-T", "-i", "--input", "--file", default=None,
        help="Read text from file (skips text dialog)",
    )
    f.add_argument("--output", "-o", default="out_fish.mp3", help="Output audio path")
    f.add_argument(
        "--model",
        default="s2.1-pro-free",
        help="Fish Audio model string (s2.1-pro-free is free under Fair Use; also s2-pro)",
    )
    f.add_argument(
        "--reference-id",
        default=None,
        help="Voice/model id from fish.audio (https://fish.audio/m/<id>). Omit for the default voice.",
    )
    f.add_argument(
        "--format",
        default="mp3",
        choices=["mp3", "wav", "opus", "flac", "pcm"],
        help="Output audio container",
    )
    f.add_argument(
        "--latency",
        default=None,
        choices=["normal", "balanced"],
        help="Latency tier (optional; omit to let the server decide)",
    )
    f.add_argument(
        "--generate-tags",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use an LLM to generate audio tags before TTS. Requires AUDIO_TAGS_LLM_PROMPT.md",
    )
    f.add_argument(
        "--tags-llm-provider",
        default=None,
        choices=["mistral", "kimi", "kilocode", "openclaw", "custom"],
        help="LLM provider for --generate-tags (default: TAGS_LLM_PROVIDER env or mistral)",
    )
    f.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter dialogs; require -t/-T explicitly",
    )
    f.set_defaults(func=cmd_fish)

    # --- neutts (NeuTTS Air, local on-device GGUF) ---
    n = sub.add_parser(
        "neutts",
        help="NeuTTS Air local on-device TTS (Q4 GGUF via llama-cpp-python; voice clone)",
    )
    n.add_argument(
        "--text",
        "-t",
        default=None,
        help='Text to synthesize (use - for stdin). Omit with only -o to open a text dialog.',
    )
    n.add_argument(
        "--text-file", "-T", "-i", "--input", "--file", default=None,
        help="Read text from file (skips text dialog)",
    )
    n.add_argument("--output", "-o", default="out_neutts.wav", help="Output audio path (WAV)")
    n.add_argument(
        "--ref",
        default=None,
        help="Reference audio WAV for cloning (3-15s, mono, 16-44kHz)",
    )
    n.add_argument(
        "--pick-ref",
        action="store_true",
        help="Open a file picker to choose the reference audio",
    )
    n.add_argument(
        "--ref-text",
        default=None,
        help="Verbatim transcript of the reference audio (or a .txt file path)",
    )
    n.add_argument(
        "--backbone",
        default="neuphonic/neutts-air-q4-gguf",
        help="HF repo of the GGUF backbone (also: neutts-air-q8-gguf, neutts-nano-*-q4/q8-gguf)",
    )
    n.add_argument(
        "--codec",
        default=_NEUTTS_DEFAULT_CODEC,
        help=(
            "HF repo of the audio codec (default neuphonic/neucodec, a torch codec "
            "that can ENCODE references for cloning). The neuphonic/neucodec-onnx-decoder* "
            "variants are decode-only and CANNOT be used with --ref cloning."
        ),
    )
    n.add_argument(
        "--device",
        default="cpu",
        help="Inference device (cpu, cuda, mps)",
    )
    n.add_argument(
        "--generate-tags",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use an LLM to generate audio tags before TTS. Requires AUDIO_TAGS_LLM_PROMPT.md",
    )
    n.add_argument(
        "--tags-llm-provider",
        default=None,
        choices=["mistral", "kimi", "kilocode", "openclaw", "custom"],
        help="LLM provider for --generate-tags (default: TAGS_LLM_PROVIDER env or mistral)",
    )
    n.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter dialogs; require -t/-T and --ref explicitly",
    )
    n.set_defaults(func=cmd_neutts)

    # --- voice-sample ---
    vs = sub.add_parser(
        "voice-sample",
        help="Preview / audition a voice from Mistral, ElevenLabs, or Gemini before using it",
    )
    vs.add_argument(
        "--provider",
        "-p",
        default=None,
        choices=["mistral", "elevenlabs", "gemini"],
        help="TTS provider (omit to pick interactively)",
    )
    vs.add_argument(
        "--voice-id",
        default=None,
        help="Voice id to sample (omit to open the provider's voice picker with preview)",
    )
    vs.add_argument(
        "--sample-text",
        default=None,
        help="Text used to generate the sample (Mistral/Gemini; default: a standard preview sentence)",
    )
    vs.add_argument(
        "--output",
        "-o",
        default=None,
        help="Save the sample audio to this path instead of playing it",
    )
    vs.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter dialogs; require --provider and --voice-id",
    )
    vs.set_defaults(func=cmd_voice_sample)

    # --- omnivoice ---
    o = sub.add_parser("omnivoice", help="OmniVoice Space (Gradio /_clone_fn)")
    o.add_argument(
        "--space",
        default="k2-fsa/OmniVoice",
        help="Space id, e.g. k2-fsa/OmniVoice or gubernac/OmniVoice",
    )
    o.add_argument(
        "--text",
        "-t",
        default=None,
        help="Omit with only -o to open a text dialog (unless --no-gui).",
    )
    o.add_argument("--text-file", "-T", "-i", "--input", "-f", "--file", default=None)
    o.add_argument("--output", "-o", default="out_omnivoice.wav")
    o.add_argument("--ref", default=None, help="Reference audio (voice clone)")
    o.add_argument("--pick-ref", action="store_true")
    o.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter; require -t/-T and --ref explicitly",
    )
    o.add_argument("--ref-text", default=None, help="Transcript of reference (optional)")
    o.add_argument("--instruct", default=None, help="Extra instruct text (optional)")
    o.add_argument("--language", default="Auto")
    o.add_argument("--steps", type=int, default=32)
    o.add_argument("--guidance", type=float, default=2.0)
    o.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True)
    o.add_argument("--speed", type=float, default=1.0)
    o.add_argument("--duration", type=float, default=None, help="Fixed duration seconds (optional)")
    o.add_argument("--preprocess", action=argparse.BooleanOptionalAction, default=True)
    o.add_argument("--postprocess", action=argparse.BooleanOptionalAction, default=True)
    o.set_defaults(func=cmd_omnivoice)

    # --- voxcpm ---
    v = sub.add_parser("voxcpm", help="openbmb/VoxCPM-Demo (/generate)")
    v.add_argument(
        "--text",
        "-t",
        default=None,
        help="Omit with only -o to open a text dialog (unless --no-gui).",
    )
    v.add_argument("--text-file", "-T", "-i", "--input", "-f", "--file", default=None)
    v.add_argument("--output", "-o", default="out_voxcpm.wav")
    v.add_argument("--ref", default=None)
    v.add_argument("--pick-ref", action="store_true")
    v.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open tkinter; require -t/-T and --ref explicitly",
    )
    v.add_argument("--control", default="", help="Optional control / style instruction")
    v.add_argument("--use-prompt-text", action="store_true", help="Ultimate cloning / transcript mode")
    v.add_argument("--prompt-text", default="", help="Transcript when --use-prompt-text")
    v.add_argument("--cfg", type=float, default=2.0)
    v.add_argument("--normalize-text", action="store_true")
    v.add_argument("--denoise-ref", action="store_true")
    v.set_defaults(func=cmd_voxcpm)

    # --- generic space ---
    s = sub.add_parser("space", help="Any Gradio Space: pass args as JSON array")
    s.add_argument("--space", required=True, help="e.g. gubernac/SAM3-Gemma4-CUDA")
    s.add_argument("--api-name", required=True, help='e.g. "/generate" or "/_clone_fn"')
    s.add_argument("--args-json", default=None, help='JSON array of arguments, e.g. ["hello", 1]')
    s.add_argument("--args-file", default=None, help="JSON file containing array of arguments")
    s.add_argument("--text", "-t", default=None, help="If used with --inject-text")
    s.add_argument("--text-file", "-T", "-i", "--input", "-f", "--file", default=None)
    s.add_argument("--ref", default=None)
    s.add_argument("--pick-ref", action="store_true")
    s.add_argument("--inject-text", default=None, help="0-based index to insert --text")
    s.add_argument("--inject-ref", default=None, help="0-based index to insert --ref path")
    s.add_argument("--output", "-o", default=None, help="Save first audio-like result here")
    s.set_defaults(func=cmd_space)

    # --- inspect ---
    i = sub.add_parser("inspect", help="List Gradio API routes for a Space")
    i.add_argument("space", help="e.g. k2-fsa/OmniVoice")
    i.set_defaults(func=cmd_inspect)

    return p


def main(argv: list[str] | None = None) -> None:
    load_env()
    argv = argv if argv is not None else sys.argv[1:]
    parser = build_parser()
    ns = parser.parse_args(argv)
    ns.func(ns)


if __name__ == "__main__":
    main()
