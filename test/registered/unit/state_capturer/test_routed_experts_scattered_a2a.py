"""DeepEP-family backend recognition in RoutedExpertsCapturer."""

import hashlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.state_capturer import routed_experts as re_mod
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
    def test_hashes_only_the_recomputed_overlap(self):
        cap = object.__new__(re_mod.RoutedExpertsCapturer)
        rows = torch.arange(18, dtype=torch.int32).reshape(6, 1, 3)
        cap.host_cache = SimpleNamespace(buffer=rows)
        pool = SimpleNamespace(req_to_token=torch.tensor([[5, 3, 1, 0, 2, 4]]))

        span = re_mod.routed_experts_span(
            cap,
            req_pool_idx=0,
            req_to_token_pool=pool,
            start=3,
            end=5,
            recomputed_start=1,
        )

        self.assertEqual(
            span,
            {
                "start": 3,
                "end": 5,
                "recomputed_prefix": {
                    "start": 1,
                    "end": 3,
                    "sha256": hashlib.sha256(rows[[3, 1]].numpy()).hexdigest(),
                },
            },
        )

    def test_cache_hit_does_not_read_prefix_rows(self):
        cap = mock.Mock()
        span = re_mod.routed_experts_span(
            cap,
            req_pool_idx=0,
            req_to_token_pool=None,
            start=3,
            end=5,
            recomputed_start=None,
        )
        self.assertEqual(span, {"start": 3, "end": 5, "recomputed_prefix": None})
        cap.get_topk.assert_not_called()


if __name__ == "__main__":
    unittest.main()
