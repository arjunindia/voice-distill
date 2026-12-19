"""Shared helpers for the voice-distill corpus pipeline.

Keep imports light: GPU-only dependencies (torch, faster_whisper, speechbrain,
voxcpm) are imported lazily inside the functions that need them.
"""

__version__ = "0.1.0"
