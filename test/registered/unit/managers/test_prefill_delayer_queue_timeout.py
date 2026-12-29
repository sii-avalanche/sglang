import time

import torch

from sglang.srt.managers.prefill_delayer import PrefillDelayer, _State
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeDelayer:
    def __init__(self, global_wait_ms):
        self._token_usage_low_watermark = None
        self._queue_min_ratio = 1.0
        self._queue_trigger_enabled = True
        self._max_delay_ms = 1000.0
        self._prefill_max_requests = 16
        self._max_delay_passes = 999
        self.skip_first_delayer = False
        self.enable_dp_attention = False
        self.dp_size = 1
        self._global_wait_ms = global_wait_ms

    def _gather_info(
        self,
        local_prefillable,
        local_token_watermark_force_allow,
        running_batch=0,
        max_prefill_bs=0,
        waiting_queue_len=0,
        queue_wait_ms=0.0,
    ):
        return torch.tensor([[1, 0, 10, 1, 0]], dtype=torch.int64), self._global_wait_ms


class TestPrefillDelayerQueueTimeout(CustomTestCase):
    def test_queue_timeout_release_is_global(self):
        for local_age_ms in (0, 1001):
            delayer = _FakeDelayer(global_wait_ms=1001)
            state = _State(
                delayed_count=1,
                start_time=time.perf_counter() - local_age_ms / 1000.0,
            )
            out = PrefillDelayer._negotiate_should_allow_prefill_pure(
                delayer,
                prev_state=state,
                local_prefillable=True,
                token_usage=0.5,
                running_batch=10,
                max_prefill_bs=1,
                max_running_requests=128,
                waiting_queue_len=0,
            )
            self.assertTrue(out.output_allow)
            self.assertEqual(out.output_reason, "wait_success")

    def test_queue_delay_continues_before_global_timeout(self):
        delayer = _FakeDelayer(global_wait_ms=500)
        state = _State(delayed_count=1, start_time=time.perf_counter())
        out = PrefillDelayer._negotiate_should_allow_prefill_pure(
            delayer,
            prev_state=state,
            local_prefillable=True,
            token_usage=0.5,
            running_batch=10,
            max_prefill_bs=1,
            max_running_requests=128,
            waiting_queue_len=0,
        )
        self.assertFalse(out.output_allow)
        self.assertEqual(out.output_reason, "delay")
