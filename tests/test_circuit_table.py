"""The table finish (table=1 or 2) against brute force, through certification and audit."""
import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest

from cssdist.circuit import DetectorModel
from cssdist.circuit_run import certify_circuit, audit_circuit


def random_model(rng):
    """Random hypergraph columns, with duplicated and three-term dependent columns so that
    neutral rows exist and neutral pruning runs alongside the table finish."""
    m, o = rng.randint(4, 10), rng.randint(1, 3)
    cols = []
    for _ in range(rng.randint(8, 16)):
        det = sum(1 << j for j in rng.sample(range(m), rng.choice([1, 2, 2, 3])))
        cols.append((det, sum(1 << j for j in range(o) if rng.random() < 0.25)))
    for _ in range(rng.randint(0, 2)):
        cols.append(rng.choice(cols))
    for _ in range(rng.randint(0, 2)):
        (a, x), (b, y) = rng.sample(cols, 2)
        cols.append((a ^ b, x ^ y))
    cols = [c for c in cols if c != (0, 0)]
    n = len(cols)
    rows = lambda bit, count: [[v for v in range(n) if cols[v][bit] >> j & 1] for j in range(count)]
    neutral = [list(s) for k in (2, 3) for s in itertools.combinations(range(n), k)
               if all(_xor(cols[v][b] for v in s) == 0 for b in (0, 1))]
    return cols, DetectorModel.from_sparse(n, rows(0, m), rows(1, o), neutral_rows=neutral)


def _xor(values):
    out = 0
    for v in values:
        out ^= v
    return out


def distance(cols, limit):
    for w in range(1, limit + 1):
        for s in itertools.combinations(range(len(cols)), w):
            if _xor(cols[v][0] for v in s) == 0 and _xor(cols[v][1] for v in s):
                return w
    return limit + 1


class TableFinishTests(unittest.TestCase):
    def test_agrees_with_brute_force_and_audits(self):
        rng = random.Random(7)
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(10):
                cols, model = random_model(rng)
                d = distance(cols, 4)
                for cutoff in sorted({max(1, d - 1), min(d, 4)}):
                    for table, skip in ((1, 1), (2, 1), (1, 2)):
                        with self.subTest(model=index, cutoff=cutoff, table=table, skip=skip):
                            out = Path(tmp) / f'{index}-{cutoff}-{table}-{skip}'
                            result = certify_circuit(model, out, cutoff=cutoff, seconds=60, table=table,
                                                     table_skip=skip)
                            self.assertEqual(result['status'], 'EXCLUDED' if cutoff < d else 'WITNESS_FOUND')
                            config = json.loads((out / 'config.json').read_text())
                            self.assertEqual((config['table'], config.get('table_skip', 1)), (table, skip))
                            self.assertEqual(audit_circuit(out), result)

    def test_default_is_unchanged_and_fixed_engine_is_refused(self):
        cols, model = random_model(random.Random(3))
        with tempfile.TemporaryDirectory() as tmp:
            result = certify_circuit(model, Path(tmp) / 'plain', cutoff=2, seconds=60)
            self.assertNotIn('table', json.loads((Path(tmp) / 'plain/config.json').read_text()))
            self.assertNotIn('table', result['terminal'])
            with self.assertRaises(ValueError):
                certify_circuit(model, Path(tmp) / 'fixed', cutoff=2, seconds=60, table=1, large_capacity=False)
            with self.assertRaises(ValueError):
                certify_circuit(model, Path(tmp) / 'bad', cutoff=2, seconds=60, table=3)
            with self.assertRaises(ValueError):
                certify_circuit(model, Path(tmp) / 'skip', cutoff=2, seconds=60, table_skip=2)


if __name__ == '__main__':
    unittest.main()
