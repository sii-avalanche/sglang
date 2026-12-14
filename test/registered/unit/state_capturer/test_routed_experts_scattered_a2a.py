"""DeepEP-family backend recognition in RoutedExpertsCapturer."""

import base64
import hashlib
import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.state_capturer import routed_experts as re_mod
from sglang.srt.state_capturer.base import BaseHostCache, TopkCaptureOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestScatteredA2ABackendHelper(CustomTestCase):
    def test_classification(self):
        expected = {
            "deepep": True,
            "deepep_v2": True,
            "none": False,
            "mooncake": False,
        }
        for value, exp in expected.items():
            with mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend(value)
            ):
                self.assertEqual(
                    re_mod._is_scattered_a2a_backend(), exp, f"backend={value}"
                )


class TestGetLocalSliceBackendBranch(CustomTestCase):
    T, L, K = 16, 3, 4

    def _capturer(self):
        cap = object.__new__(re_mod.RoutedExpertsCapturer)
        buf = torch.arange(self.T * self.L * self.K, dtype=torch.int32).reshape(
            self.T, self.L, self.K
        )
        cap.device_cache = SimpleNamespace(buffer=buf)
        cap.topk_size = self.K
        return cap, buf

    def _slice(self, cap, n_local):
        fb = SimpleNamespace(out_cache_loc=torch.empty(n_local))
        return cap._get_local_slice(fb, can_run_graph=False, cuda_graph_batch=None)

    def test_deepep_v2_reads_buffer_head(self):
        cap, buf = self._capturer()
        with (
            mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=True),
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend("deepep_v2")
            ),
        ):
            out = self._slice(cap, n_local=5)
        self.assertTrue(torch.equal(out, buf[0:5, :, : self.K]))

    def test_deepep_v2_matches_deepep(self):
        cap, _ = self._capturer()
        outs = []
        for backend in ("deepep", "deepep_v2"):
            with (
                mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=True),
                mock.patch.object(
                    re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend(backend)
                ),
            ):
                outs.append(self._slice(cap, n_local=7))
        self.assertTrue(torch.equal(outs[0], outs[1]))

    def test_tp_moe_reads_global_offset(self):
        cap, buf = self._capturer()
        with (
            mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=True),
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend("none")
            ),
            mock.patch.object(re_mod, "get_dp_local_slice_cpu", return_value=(6, 4)),
        ):
            out = self._slice(cap, n_local=999)
        self.assertTrue(torch.equal(out, buf[6:10, :, : self.K]))


class TestRoutedExpertsSpan(CustomTestCase):
    def setUp(self):
        self.cap = object.__new__(re_mod.RoutedExpertsCapturer)
        self.cap._routing_blocks = OrderedDict()
        self.host = object.__new__(BaseHostCache)
        self.host.buffer = torch.arange(520, dtype=torch.int32).reshape(520, 1, 1)
        self.host.write_versions = None
        self.host._write_id = 0
        self.cap.host_cache = self.host
        self.pool = SimpleNamespace(req_to_token=torch.arange(519, -1, -1)[None, :])

    def span(self, start, end, previous):
        return re_mod.routed_experts_span(
            self.cap,
            req_pool_idx=0,
            req_to_token_pool=self.pool,
            delta=self.host.buffer[self.pool.req_to_token[0, start:end]],
            previous=previous,
            start=start,
            recomputed_start=None,
        )

    def test_extending_a_partial_block_is_not_a_patch(self):
        original = self.span(0, 259, "")
        self.assertTrue(re_mod.valid_routing_digests(original["digests"], 259))
        self.assertFalse(re_mod.valid_routing_digests(original["digests"], 256))
        self.assertFalse(re_mod.valid_routing_digests("z" * 64, 256))
        second = self.span(259, 520, original["digests"])
        self.assertEqual(second["patches"], [])
        self.assertEqual(len(second["digests"]), 3 * 64)
        with mock.patch.object(hashlib, "sha256", wraps=hashlib.sha256) as sha:
            self.assertEqual(self.span(520, 520, second["digests"])["patches"], [])
            sha.assert_not_called()

    def test_slot_overwrite_and_cache_substitution(self):
        original = self.span(0, 259, "")
        TopkCaptureOutput(
            torch.tensor([519]), torch.tensor([[[-1]]], dtype=torch.int32), self.host
        ).finalize()
        changed = self.span(259, 520, original["digests"])
        (patch,) = changed["patches"]
        self.assertEqual((patch["start"], patch["end"]), (0, 256))
        expected = self.host.buffer[self.pool.req_to_token[0, :256]].numpy()
        self.assertEqual(base64.b64decode(patch["experts"]), expected.tobytes())
        self.pool.req_to_token[0, 257] = 0
        changed = self.span(259, 520, original["digests"])
        self.assertEqual(
            [(p["start"], p["end"]) for p in changed["patches"]], [(0, 256), (256, 259)]
        )
        self.assertEqual(self.span(520, 520, changed["digests"])["patches"], [])


if __name__ == "__main__":
    unittest.main()
