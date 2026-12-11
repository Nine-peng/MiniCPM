"""Only the two integration gaps identified in A's review; no real model."""
import unittest
from unittest.mock import patch

from course.src.batching import prepare_batches
from course.src.inference import Request, run_inference
from course.tests.test_batching_plan import _LengthTokenizer
from course.tests.test_inference_events import FakeModel, FakeTokenizer


class IntegrationGapTests(unittest.TestCase):
    def test_prepare_includes_length_measurement(self):
        # Complete preparation is 700ms; inner sorting alone is only 10ms.
        with patch('course.src.batching.planner.time.perf_counter',
                   side_effect=[0.0, 0.6, 0.61, 0.7]):
            plan = prepare_batches(_LengthTokenizer(), ['a', 'bbbb', 'cc'], 2, 'length')
        self.assertEqual(plan.lengths, [2, 5, 3])
        self.assertEqual(plan.batches, [[1, 2], [0]])
        self.assertAlmostEqual(plan.prepare_ms, 700)

    def test_failed_batch_keeps_membership_and_next_batch_runs(self):
        class FailFirst(FakeModel):
            calls = 0

            def generate(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError('synthetic first batch failure')
                return super().generate(**kwargs)

        payload = run_inference(
            FailFirst([[5, 2]]), FakeTokenizer([3, 4]),
            [Request('a', 'a'), Request('b', 'bb'), Request('c', 'ccc')],
            {'max_new_tokens': 4, 'capture_events': False}, batch_size=2,
            batch_plan=[['b', 'a'], ['c']])
        self.assertEqual([r.request_id for r in payload['results']], ['a', 'b', 'c'])
        self.assertEqual([r.batch_id for r in payload['results']], [0, 0, 1])
        failed, ok = payload['batches']
        self.assertEqual(failed['request_ids'], ['b', 'a'])
        self.assertEqual(failed['status'], 'error')
        self.assertIn('synthetic first batch failure', failed['error'])
        self.assertIsNone(failed['tokens_per_s'])
        self.assertIsNone(failed['batch_elapsed_ms'])
        self.assertEqual(ok['request_ids'], ['c'])
        self.assertEqual(payload['results'][2].status, 'ok')


if __name__ == '__main__':
    unittest.main()
