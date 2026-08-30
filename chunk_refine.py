"""Pure planning/slicing helpers for quality-preserving temporal refinement."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class RefineChunk:
    index: int
    core_start: int
    core_end: int
    window_start: int
    window_end: int

    @property
    def core_in_window(self):
        return self.core_start - self.window_start, self.core_end - self.window_start


def plan_chunks(total_frames, segment_lengths, overlap_frames, fallback_core=32):
    total = int(total_frames)
    overlap = max(0, int(overlap_frames))
    lengths = [int(x) for x in (segment_lengths or []) if int(x) > 0]
    if sum(lengths) != total:
        lengths = []
        remaining = total
        while remaining > 0:
            take = min(max(1, int(fallback_core)), remaining)
            lengths.append(take)
            remaining -= take

    chunks = []
    cursor = 0
    for i, length in enumerate(lengths):
        core_start, core_end = cursor, cursor + length
        chunks.append(RefineChunk(
            i, core_start, core_end,
            max(0, core_start - overlap), min(total, core_end + overlap),
        ))
        cursor = core_end
    if cursor != total:
        raise ValueError(f"chunk cores cover {cursor} frames, expected {total}")
    return chunks


def slice_tensor_time(tensor, start, end):
    return torch.narrow(tensor, 2, int(start), int(end) - int(start))


def proportional_bounds(start, end, source_total, target_total):
    """Map half-open video bounds to a second stream without gaps."""
    if source_total <= 0 or target_total <= 0:
        return 0, 0
    a = int(math.floor(int(start) * target_total / source_total))
    b = int(math.floor(int(end) * target_total / source_total))
    if int(end) >= source_total:
        b = target_total
    return max(0, a), min(target_total, max(a, b))


def shifted_promptrelay_segments(spec, window_start):
    try:
        from .vendor.prompt_relay import build_segments
    except ImportError:  # direct module import in focused unit tests
        from vendor.prompt_relay import build_segments
    q = build_segments(
        spec["token_ranges"], spec["segment_lengths"],
        spec.get("epsilon", 1e-3), spec.get("relay_options"),
    )
    for item in q:
        item["midpoint"] = item["midpoint"] - int(window_start)
    return q
