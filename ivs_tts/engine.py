"""Headless TTS synthesis for use from services (no tkinter dialogs)."""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path
from typing import Any

import tts_cli


class TTSProvider(str, Enum):
    elevenlabs = "elevenlabs"
    mistral = "mistral"
    gemini = "gemini"
    gemini_multi = "gemini-multi"
    fish = "fish"
    neutts = "neutts"
    omnivoice = "omnivoice"
    voxcpm = "voxcpm"
    space = "space"


def _ns(**kwargs: Any) -> argparse.Namespace:
    return argparse.Namespace(**kwargs)


def _coerce_provider(provider: TTSProvider | str) -> TTSProvider:
    if isinstance(provider, TTSProvider):
        return provider
    return TTSProvider(str(provider).lower().strip())


def synthesize_to_file(
    *,
    text: str,
    output: Path,
    provider: TTSProvider | str,
    no_gui: bool = True,
    **options: Any,
) -> Path:
    """Synthesize ``text`` to ``output`` using the given provider.

    Raises ``RuntimeError`` or ``SystemExit`` on provider/config errors.
    """
    if not text.strip():
        raise ValueError("Cannot synthesize empty text")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    provider = _coerce_provider(provider)
    tts_cli.load_env()

    if provider == TTSProvider.elevenlabs:
        voice_id = options.get("voice_id")
        if not voice_id:
            raise RuntimeError("elevenlabs requires voice_id")
        ns = _ns(
            text=text,
            text_file=None,
            output=str(output),
            model=options.get("model", "eleven_multilingual_v2"),
            format=options.get("format", "mp3_44100_128"),
            voice_id=voice_id,
            stability=options.get("stability"),
            similarity_boost=options.get("similarity_boost"),
            style=options.get("style"),
            speaker_boost=options.get("speaker_boost"),
            pick_model=False,
            generate_tags=options.get("generate_tags", False),
            tags_llm_provider=options.get("tags_llm_provider"),
            no_gui=no_gui,
        )
        tts_cli.cmd_elevenlabs(ns)
        return output

    if provider == TTSProvider.mistral:
        ns = _ns(
            text=text,
            text_file=None,
            output=str(output),
            model=options.get("model", "voxtral-mini-tts-2603"),
            format=options.get("format", "mp3"),
            voice_id=options.get("voice_id"),
            ref=options.get("ref"),
            pick_ref=False,
            no_gui=no_gui,
        )
        if not ns.voice_id and not ns.ref:
            raise RuntimeError("mistral requires voice_id or ref")
        tts_cli.cmd_mistral(ns)
        return output

    if provider == TTSProvider.gemini:
        ns = _ns(
            text=text,
            text_file=None,
            output=str(output),
            model=options.get("model", "gemini-2.5-flash-preview-tts"),
            voice=options.get("voice", "Kore"),
            generate_tags=options.get("generate_tags", False),
            tags_llm_provider=options.get("tags_llm_provider"),
            no_gui=no_gui,
        )
        tts_cli.cmd_gemini(ns)
        return output

    if provider == TTSProvider.gemini_multi:
        speaker1 = options.get("speaker1", "Joe")
        voice1 = options.get("voice1", "Kore")
        speaker2 = options.get("speaker2", "Jane")
        voice2 = options.get("voice2", "Puck")
        ns = _ns(
            text=text,
            text_file=None,
            output=str(output),
            model=options.get("model", "gemini-2.5-flash-preview-tts"),
            speaker1=speaker1,
            voice1=voice1,
            speaker2=speaker2,
            voice2=voice2,
            generate_tags=options.get("generate_tags", False),
            tags_llm_provider=options.get("tags_llm_provider"),
            no_gui=no_gui,
        )
        tts_cli.cmd_gemini_multi(ns)
        return output

    if provider == TTSProvider.fish:
        ns = _ns(
            text=text,
            text_file=None,
            output=str(output),
            model=options.get("model", "s2.1-pro-free"),
            reference_id=options.get("reference_id"),
            format=options.get("format", "mp3"),
            latency=options.get("latency"),
            generate_tags=options.get("generate_tags", False),
            tags_llm_provider=options.get("tags_llm_provider"),
            no_gui=no_gui,
        )
        tts_cli.cmd_fish(ns)
        return output

    if provider == TTSProvider.neutts:
        ref = options.get("ref")
        if not ref:
            raise RuntimeError("neutts requires ref (reference audio path)")
        ref_text = options.get("ref_text")
        if not ref_text:
            raise RuntimeError("neutts requires ref_text (transcript of reference audio)")
        ns = _ns(
            text=text,
            text_file=None,
            output=str(output),
            ref=ref,
            pick_ref=False,
            ref_text=ref_text,
            backbone=options.get("backbone", "neuphonic/neutts-air-q4-gguf"),
            codec=options.get("codec", "neuphonic/neucodec"),
            device=options.get("device", "cpu"),
            generate_tags=options.get("generate_tags", False),
            tags_llm_provider=options.get("tags_llm_provider"),
            no_gui=no_gui,
        )
        tts_cli.cmd_neutts(ns)
        return output

    if provider == TTSProvider.omnivoice:
        ref = options.get("ref")
        if not ref:
            raise RuntimeError("omnivoice requires ref (reference audio path)")
        ns = _ns(
            text=text,
            text_file=None,
            output=str(output),
            space=options.get("space", "k2-fsa/OmniVoice"),
            ref=ref,
            pick_ref=False,
            no_gui=no_gui,
            ref_text=options.get("ref_text"),
            instruct=options.get("instruct"),
            language=options.get("language", "Auto"),
            steps=int(options.get("steps", 32)),
            guidance=float(options.get("guidance", 2.0)),
            denoise=options.get("denoise", True),
            speed=float(options.get("speed", 1.0)),
            duration=options.get("duration"),
            preprocess=options.get("preprocess", True),
            postprocess=options.get("postprocess", True),
        )
        tts_cli.cmd_omnivoice(ns)
        return output

    if provider == TTSProvider.voxcpm:
        ref = options.get("ref")
        if not ref:
            raise RuntimeError("voxcpm requires ref (reference audio path)")
        ns = _ns(
            text=text,
            text_file=None,
            output=str(output),
            ref=ref,
            pick_ref=False,
            no_gui=no_gui,
            control=options.get("control", ""),
            use_prompt_text=options.get("use_prompt_text", False),
            prompt_text=options.get("prompt_text", ""),
            cfg=float(options.get("cfg", 2.0)),
            normalize_text=options.get("normalize_text", False),
            denoise_ref=options.get("denoise_ref", False),
        )
        tts_cli.cmd_voxcpm(ns)
        return output

    if provider == TTSProvider.space:
        space = options.get("space")
        api_name = options.get("api_name")
        if not space or not api_name:
            raise RuntimeError("space provider requires space and api_name")
        ns = _ns(
            text=options.get("inject_text") is not None and text or None,
            text_file=None,
            space=space,
            api_name=api_name,
            args_json=options.get("args_json"),
            args_file=options.get("args_file"),
            ref=options.get("ref"),
            pick_ref=False,
            inject_text=options.get("inject_text"),
            inject_ref=options.get("inject_ref"),
            output=str(output),
        )
        tts_cli.cmd_space(ns)
        return output

    raise ValueError(f"Unknown TTS provider: {provider}")


def synthesize_slides(
    slides: list[dict[str, Any]],
    out_dir: Path,
    *,
    provider: TTSProvider | str,
    **options: Any,
) -> list[dict[str, str]]:
    """Generate one audio clip per slide as ``slide_{n}.{ext}``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provider = _coerce_provider(provider)

    if provider == TTSProvider.elevenlabs:
        ext = "mp3"
    elif provider == TTSProvider.mistral:
        ext = options.get("format", "mp3")
    elif provider == TTSProvider.fish:
        ext = options.get("format", "mp3")
    else:
        ext = "wav"

    rendered: list[dict[str, str]] = []
    for slide in slides:
        slide_number = int(slide.get("slide_number", 0) or 0)
        slide_text = str(slide.get("text", "")).strip()
        if slide_number < 1 or not slide_text:
            continue
        clip_path = out_dir / f"slide_{slide_number}.{ext}"
        synthesize_to_file(
            text=slide_text,
            output=clip_path,
            provider=provider,
            **options,
        )
        rendered.append(
            {
                "slide_number": str(slide_number),
                "text": slide_text,
                "audio_path": str(clip_path),
            }
        )

    if not rendered:
        raise RuntimeError("Slide synthesis produced no clips")
    return rendered
