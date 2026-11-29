"""Warmth Without Sycophancy pilot package.

On Apple-silicon (MPS) the caching allocator can grow without bound during batched
generation (the KV cache is re-allocated at every step), which caused >25 GB footprints and
swapping on a 24 GB machine. Cap it unless the user has set their own limits. These variables
must be set before torch initialises MPS.
"""
import os

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.75")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")
