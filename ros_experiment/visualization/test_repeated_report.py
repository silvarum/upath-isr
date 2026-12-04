import unittest
import json
from pathlib import Path
import tempfile

from repeated_report import aggregate_runs, sample_statistics, make_report, worker_restart_indices


class RepeatedStatisticsTests(unittest.TestCase):
    def test_cpu_and_gpu_reports_validate_requested_backend(self):
        for device, mode in (('cpu', 'torchscript_frozen'), ('cuda:0', 'cuda_graph')):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                trials = []
                for number in (1, 2):
                    suite = root/f'run{number}'
                    trials.append({'number':number, 'status':'complete', 'suite_directory':str(suite)})
                    for name in ('upf_city','upf_indoor'):
                        path = suite/name
                        path.mkdir(parents=True)
                        metrics = [{'state':'upath', 'values':{
                            'plugin_total_time_ms':float(number+offset),
                            'factor_cache_hit':offset==0, 'model_execution_mode':mode}}
                            for offset in (0,10)]
                        (path/'result.json').write_text(json.dumps({
                            'device':device, 'diagnostics':metrics, 'status':'succeeded',
                            'action_status':4, 'error_code':0, 'ground_truth_error_m':.1}))
                manifest = root/'manifest.json'
                manifest.write_text(json.dumps({'device':device, 'execution_mode':mode,
                    'repeats':2,'trials':trials,'scenarios':['upf_city','upf_indoor'],'methodology':{}}))
                result = make_report(manifest)
                self.assertEqual(result['device'],device)
                self.assertEqual(result['scenarios']['upf_city']['groups']['all']['equal_run_weight']['count'],4)
                self.assertTrue((root/'calls.csv').exists())

    def test_worker_restart_needs_log_evidence_pid_change_and_unmeasured_latency(self):
        def call(pid, latency, unmeasured=0):
            return {'model_pid': pid, 'plugin_total_time_ms': latency,
                    'plugin_unmeasured_time_ms': unmeasured}

        metrics = [
            call(2, 4000, 3900),  # First observed PID.
            call(2, 1500, 1200),  # Same PID.
            call(3, 5500, 5000),  # New worker with corroborating log.
            call(4, 5000, 1200),  # Too much time accounted for by normal stages.
            call(5, 5500, 5000),  # No corresponding worker-ready log.
        ]
        log = '\n'.join(f'worker ready: {json.dumps({"model_pid": pid})}' for pid in (2, 3, 4))
        self.assertEqual(worker_restart_indices(metrics, log), {2})

    def test_equal_run_weight_does_not_overweight_long_run(self):
        s = aggregate_runs([[1.]*100, [100.]])
        self.assertEqual(s['equal_run_weight']['p75_ms'], 100.)
        self.assertEqual(s['pooled_calls']['p75_ms'], 1.)
        self.assertEqual(s['equal_run_weight']['mean_ms'], 50.5)
        self.assertEqual(s['equal_run_weight']['count'], 101)

    def test_maximum_is_worst_call_not_mean_of_maxima(self):
        s = aggregate_runs([[1., 2.], [3., 110.]])
        self.assertEqual(s['equal_run_weight']['max_ms'], 110.)
        self.assertEqual(s['variation_between_runs']['max_ms']['mean'], 56.)
        self.assertEqual(s['equal_run_weight']['over_budget_count'], 1)

    def test_sample_sd_uses_runs_as_experimental_units(self):
        s = aggregate_runs([[float(i)] for i in range(1, 6)])
        self.assertEqual(s['variation_between_runs']['mean_ms']['mean'], 3.)
        self.assertAlmostEqual(s['variation_between_runs']['mean_ms']['sample_sd'], 2.5**.5)

    def test_quartiles_and_tail_quantiles(self):
        s = sample_statistics([0., 10., 20., 30., 40.])
        self.assertEqual((s['p25_ms'], s['p50_ms'], s['p75_ms']), (10., 20., 30.))
        self.assertEqual(s['count'], 5)
        self.assertAlmostEqual(s['p99_ms'], 39.6)

    def test_invalid_samples_are_not_silently_dropped(self):
        for sample in ([], [float('nan')], [float('inf')], [-1.], [[1.]]):
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                sample_statistics(sample)
        with self.assertRaises(ValueError):
            aggregate_runs([])


if __name__ == '__main__':
    unittest.main()
