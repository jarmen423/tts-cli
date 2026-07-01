"""Programmatic TTS API extracted from the unified TTS CLI."""

from ivs_tts.engine import TTSProvider, synthesize_to_file, synthesize_slides

__all__ = ["TTSProvider", "synthesize_to_file", "synthesize_slides"]
