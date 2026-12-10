"""The shell status reflects the audited outcome of the requested operation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cssdist import DetectorModel


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


class ExitCodeTests(unittest.TestCase):
    def run_cli(self, expected_exit, *args):
        proc = subprocess.run([sys.executable, '-m', 'cssdist', *map(str, args)],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, expected_exit, proc.stderr or proc.stdout)
        return json.loads(proc.stderr if expected_exit == 2 else proc.stdout)

    def test_certification_and_direct_audit(self):
        backends = [
            ('certify', 'audit', 'steane.json', 'CERTIFIED_INTERVAL'),
            ('certify-stabilizer', 'audit-stabilizer', 'five_qubit.json', 'CERTIFIED_INTERVAL'),
            ('certify-circuit', 'audit-circuit', 'circuit_three_fault_chain.json', 'EXCLUDED'),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for certify, audit, example, exclusion in backends:
                exact_status = 'EXCLUDED' if certify == 'certify-circuit' else 'EXACT_DISTANCE'
                cases = [(1, [], exclusion, None, 0),
                         (2, [], exact_status, 3, 0),
                         (3, [], 'WITNESS_FOUND', None, 10),
                         (2, ['--node-cap', '1'], 'INCOMPLETE', None, 75)]
                for cutoff, options, status, exact, exit_code in cases:
                    with self.subTest(action=certify, status=status):
                        run = Path(tmp) / f'{certify}-{cutoff}-{status}'
                        result = self.run_cli(exit_code, certify, EXAMPLES / example,
                                              '--out', run, '--cutoff', cutoff, *options)
                        checked = self.run_cli(exit_code, audit, run)
                        for report in (result, checked):
                            self.assertEqual(report['status'], status)
                            self.assertEqual(report['exact_distance'], exact)

    def test_weight_one_witness_uses_the_reported_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model.json'
            DetectorModel.from_sparse(2, [[1]], [[0]]).save(model)
            for name, options in [('direct', []), ('window', ['--window-search', 1])]:
                run = root / name
                result = self.run_cli(0, 'certify-circuit', model, '--out', run, '--cutoff', 1,
                                      *options)
                self.assertEqual(result['status'], 'WITNESS_FOUND')
                self.assertEqual(result['distance_lower_bound'], 1)
                self.assertEqual(result['distance_upper_bound'], 1)
                self.assertEqual(result['exact_distance'], 1)
                self.assertEqual(self.run_cli(0, 'audit-circuit', run), result)

            # A checked input witness closes the same interval if the search hits its cap.
            supplied = root / 'supplied.json'
            DetectorModel.from_sparse(2, [[1]], [[0]], witnesses=[[0]]).save(supplied)
            limited = root / 'limited'
            result = self.run_cli(0, 'certify-circuit', supplied, '--out', limited,
                                  '--cutoff', 1, '--node-cap', 0)
            self.assertEqual(result['status'], 'INCOMPLETE')
            self.assertEqual(result['checked_witnesses'], [])
            self.assertEqual(result['distance_lower_bound'], 1)
            self.assertEqual(result['exact_distance'], 1)
            self.assertEqual(self.run_cli(0, 'audit-circuit', limited), result)

    def test_archive_and_calibration_report_their_own_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'witness'
            code = EXAMPLES / 'steane.json'
            self.run_cli(10, 'certify', code, '--out', run, '--cutoff', 3)
            archive = root / 'evidence.tar.gz'
            self.run_cli(0, 'export', run, '--output', archive)
            checked = self.run_cli(0, 'audit-bundle', archive)
            self.assertEqual(checked['status'], 'PASS')
            self.assertEqual(checked['result']['status'], 'WITNESS_FOUND')
            archive.write_bytes(archive.read_bytes()[:8])
            self.assertEqual(self.run_cli(2, 'audit-bundle', archive)['status'],
                             'ERROR_NO_NEW_LOWER_BOUND')

            samples = root / 'samples'
            result = self.run_cli(0, 'calibrate', code, '--out', samples, '--cutoff', 3,
                                  '--samples', 7)
            self.assertEqual(result['sectors']['Z']['status'], 'WITNESS_FOUND')
            self.assertIsNone(result['distance_claim'])
            self.assertEqual(self.run_cli(0, 'audit-calibration', samples), result)


if __name__ == '__main__':
    unittest.main()
