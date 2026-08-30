import unittest
import pathlib
import sys
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from chunk_refine import (
    plan_chunks, proportional_bounds, shifted_promptrelay_segments,
    slice_tensor_time,
)
from vendor.prompt_relay import build_segments, build_temporal_cost


class ChunkPlanTests(unittest.TestCase):
    def test_prompt_group_cores_cover_once(self):
        chunks = plan_chunks(15, [4, 5, 6], 2)
        self.assertEqual([(c.core_start, c.core_end) for c in chunks], [(0, 4), (4, 9), (9, 15)])
        self.assertEqual([(c.window_start, c.window_end) for c in chunks], [(0, 6), (2, 11), (7, 15)])

    def test_fallback_has_no_gap(self):
        chunks = plan_chunks(70, [], 4, fallback_core=32)
        self.assertEqual(chunks[0].core_start, 0)
        self.assertEqual(chunks[-1].core_end, 70)
        self.assertEqual(sum(c.core_end - c.core_start for c in chunks), 70)

    def test_proportional_bounds_cover_target(self):
        bounds = [proportional_bounds(a, b, 10, 7) for a, b in ((0, 3), (3, 6), (6, 10))]
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], 7)
        self.assertEqual(bounds[0][1], bounds[1][0])
        self.assertEqual(bounds[1][1], bounds[2][0])

    def test_shifted_promptrelay_mask_matches_full_slice(self):
        spec = {
            "token_ranges": [(2, 4), (4, 6)],
            "segment_lengths": [4, 6],
            "epsilon": 0.001,
            "relay_options": None,
        }
        full_q = build_segments(spec["token_ranges"], spec["segment_lengths"], 0.001)
        full = build_temporal_cost(full_q, 20, 8, "cpu", torch.float32, 2)
        shifted_q = shifted_promptrelay_segments(spec, 3)
        window = build_temporal_cost(shifted_q, 10, 8, "cpu", torch.float32, 2)
        torch.testing.assert_close(window, full[6:16])

    def test_overlap_noise_uses_identical_global_values(self):
        noise = torch.arange(1 * 2 * 12 * 2 * 2).reshape(1, 2, 12, 2, 2)
        left = slice_tensor_time(noise, 0, 8)
        right = slice_tensor_time(noise, 4, 12)
        torch.testing.assert_close(left[:, :, 4:8], right[:, :, 0:4])


if __name__ == "__main__":
    unittest.main()
