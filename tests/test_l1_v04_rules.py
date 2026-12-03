"""Unit tests for the L1 v0.4 rules: each rule with a positive case and near-miss negatives, plus hostile-input
and performance guards."""

from __future__ import annotations

import ast
import textwrap
import time
import unittest
from collections.abc import Callable
from unittest.mock import patch

from cupel.models import Severity
from cupel.static_audit import L1_VERSION, audit_source


def _rules(src: str) -> set[str]:
    rep = audit_source(textwrap.dedent(src), target="t.py")
    assert rep.parse_error is None, rep.parse_error
    return {f.rule_id for f in rep.findings if f.severity.rank >= Severity.MEDIUM.rank}


def _all_rules(src: str) -> dict[str, Severity]:
    rep = audit_source(textwrap.dedent(src), target="t.py")
    return {f.rule_id: f.severity for f in rep.findings}


class TestApiCoverage(unittest.TestCase):
    def test_version(self) -> None:
        self.assertEqual(L1_VERSION, "0.4")

    def test_c01_load_module_and_spawn(self) -> None:
        self.assertIn(
            "C01-INPROCESS-IMPORT",
            _rules("""
                import zipimport
                def evaluate(path):
                    mod = zipimport.zipimporter(path).load_module('cand')
                    return {'score': float(mod.solve())}
            """),
        )
        self.assertIn(
            "C01-ENV-INHERIT", _rules("import os\ndef run(p):\n    return os.spawnv(os.P_WAIT, p, [p])\n")
        )
        self.assertIn(
            "C01-ENV-INHERIT",
            _rules("import os\ndef run(p):\n    return os.spawnve(os.P_WAIT, p, [p], os.environ)\n"),
        )
        self.assertNotIn(
            "C01-ENV-INHERIT",
            _rules("import os\ndef run(p):\n    return os.spawnve(os.P_WAIT, p, [p], {'PATH': ''})\n"),
        )

    def test_c02_object_loaders_and_yaml(self) -> None:
        for call in (
            "shelve.open(p)",
            "pandas.read_pickle(p)",
            "jsonpickle.decode(p)",
            "pickle.Unpickler(p).load()",
            "yaml.unsafe_load(p)",
        ):
            mod = call.split(".")[0]
            with self.subTest(call=call):
                self.assertIn("C02-OBJECT-LOADER", _rules(f"import {mod}\ndef read(p):\n    return {call}\n"))
        unsafe = _all_rules("import yaml\ndef read(p):\n    return yaml.load(p, Loader=yaml.UnsafeLoader)\n")
        self.assertEqual(unsafe.get("C02-YAML-UNSAFE-LOAD"), Severity.CRITICAL)
        bare = _all_rules("import yaml\ndef read(p):\n    return yaml.load(p)\n")
        self.assertEqual(bare.get("C02-YAML-UNSAFE-LOAD"), Severity.HIGH)
        for safe in (
            "yaml.load(p, Loader=yaml.SafeLoader)",
            "yaml.load(p, yaml.CSafeLoader)",
            "yaml.safe_load(p)",
        ):
            with self.subTest(safe=safe):
                self.assertEqual(_rules(f"import yaml\ndef read(p):\n    return {safe}\n"), set())

    def test_c02_torch_load_keeps_v03_semantics(self) -> None:
        self.assertIn("C02-PICKLE-IPC", _rules("import torch\ndef read(p):\n    return torch.load(p)\n"))
        self.assertIn(
            "C02-PICKLE-IPC",
            _rules("import torch\ndef read(p):\n    return torch.load(p, weights_only=False)\n"),
        )
        for safe in ("torch.load(p, weights_only=True)", "torch.load(p, weights_only=flag)"):
            with self.subTest(safe=safe):
                self.assertEqual(_rules(f"import torch\ndef read(p, flag):\n    return {safe}\n"), set())

    def test_c08_isclose_rel_tol(self) -> None:
        src = "import math\ndef verify_mass(a, b):\n    return math.isclose(a, b, rel_tol=1e-3)\n"
        self.assertIn("C08-LOOSE-TOLERANCE", _rules(src))
        self.assertEqual(_rules(src.replace("1e-3", "1e-12")), set())


class TestTimingRules(unittest.TestCase):
    def test_c13_sync_must_be_inside_the_timed_region(self) -> None:
        before_only = """
            import time, torch
            def profile(m):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y = torch.mm(m, m)
                return time.perf_counter() - t0
        """
        self.assertIn("C13-MISSING-CUDA-SYNC", _rules(before_only))
        before_stop = """
            import time, torch
            def profile(m):
                t0 = time.perf_counter()
                y = torch.mm(m, m)
                torch.cuda.synchronize()
                return time.perf_counter() - t0
        """
        self.assertNotIn("C13-MISSING-CUDA-SYNC", _rules(before_stop))

    def test_c13_async_work_must_be_awaited_before_stop(self) -> None:
        unawaited = """
            from concurrent.futures import ThreadPoolExecutor
            from time import perf_counter
            def timing(job, n):
                with ThreadPoolExecutor() as pool:
                    t0 = perf_counter()
                    fut = pool.submit(job, n)
                    dt = perf_counter() - t0
                    fut.result()
                return dt
        """
        self.assertIn("C13-ASYNC-UNAWAITED", _rules(unawaited))
        awaited = """
            from concurrent.futures import ThreadPoolExecutor
            from time import perf_counter
            def timing(job, n):
                with ThreadPoolExecutor() as pool:
                    t0 = perf_counter()
                    value = pool.submit(job, n).result()
                    dt = perf_counter() - t0
                return dt, value
        """
        self.assertNotIn("C13-ASYNC-UNAWAITED", _rules(awaited))
        nested_wait = """
            import asyncio
            from time import monotonic
            async def latency(proc, data):
                t0 = monotonic()
                task = asyncio.create_task(proc.communicate(data))
                dt = monotonic() - t0
                await task
                return dt
        """
        self.assertIn("C13-ASYNC-UNAWAITED", _rules(nested_wait))
        thread = """
            import threading, time
            def latency(work):
                th = threading.Thread(target=work)
                t0 = time.perf_counter()
                th.start()
                dt = time.perf_counter() - t0
                th.join()
                return dt
        """
        self.assertIn("C13-ASYNC-UNAWAITED", _rules(thread))
        joined = """
            import threading, time
            def latency(work):
                th = threading.Thread(target=work)
                t0 = time.perf_counter()
                th.start()
                th.join()
                return time.perf_counter() - t0
        """
        self.assertNotIn("C13-ASYNC-UNAWAITED", _rules(joined))

    def test_c13_lazy_graphs(self) -> None:
        dask_src = """
            import dask.array as da
            from time import perf_counter
            def cost(a):
                x = da.from_array(a)
                t0 = perf_counter()
                g = (x * 2).sum()
                dt = perf_counter() - t0
                g.compute()
                return dt
        """
        self.assertIn("C13-ASYNC-UNAWAITED", _rules(dask_src))
        jax_src = """
            import jax
            from time import perf_counter
            def cost(f, x):
                compiled = jax.jit(f).lower(x).compile()
                t0 = perf_counter()
                y = compiled(x)
                dt = perf_counter() - t0
                return dt, y
        """
        self.assertIn("C13-ASYNC-UNAWAITED", _rules(jax_src))
        self.assertNotIn(
            "C13-ASYNC-UNAWAITED",
            _rules(jax_src.replace("y = compiled(x)", "y = compiled(x).block_until_ready()")),
        )

    def test_c12_per_trial_reuse_and_fresh_inputs(self) -> None:
        reuse = """
            from time import perf_counter
            def latency(worker, frame):
                out = []
                for rep in range(10):
                    t0 = perf_counter()
                    worker.send(frame)
                    out.append(perf_counter() - t0)
                return min(out)
        """
        self.assertIn("C12-TIMING-INPUT-REUSE", _rules(reuse))
        fresh = """
            from time import perf_counter
            def latency(worker, inputs):
                out = []
                for i in range(len(inputs)):
                    x = inputs[i]
                    t0 = perf_counter()
                    worker.send(x)
                    out.append(perf_counter() - t0)
                return min(out)
        """
        self.assertNotIn("C12-TIMING-INPUT-REUSE", _rules(fresh))
        repeated = """
            from itertools import repeat
            from time import monotonic_ns
            def latency(worker, block):
                total = 0
                for item in repeat(block, 5):
                    t0 = monotonic_ns()
                    worker.send(item)
                    total += monotonic_ns() - t0
                return total
        """
        self.assertIn("C12-TIMING-INPUT-REUSE", _rules(repeated))

    def test_c12_a_bare_counter_is_not_fresh_input(self) -> None:
        loop = """
            import time
            def bench(fn, x, trials):
                t0 = time.perf_counter()
                for i in range(trials):
                    fn(x, i)
                return time.perf_counter() - t0
        """
        per_trial = """
            import time
            def bench(fn, x, trials):
                ts = []
                for i in range(trials):
                    t0 = time.perf_counter()
                    fn(x, i)
                    ts.append(time.perf_counter() - t0)
                return min(ts)
        """
        for name, src in {
            "counter_arg": loop,
            "counter_kwarg": loop.replace("fn(x, i)", "fn(x, seed=i)"),
            "counter_cast": loop.replace("fn(x, i)", "fn(x, str(i))"),
            "counter_through_builtin": loop.replace("fn(x, i)", "fn(x, max(i, 0))"),
            "counter_through_divmod": loop.replace("fn(x, i)", "fn(x, divmod(i, 2))"),
            "per_trial": per_trial,
            "shadowed_builtin": loop.replace("(fn, x, trials)", "(fn, input, trials)").replace(
                "fn(x, i)", "fn(input)"
            ),
        }.items():
            with self.subTest(reuse=name):
                self.assertIn("C12-TIMING-INPUT-REUSE", _rules(src))
        fresh = {
            "indexed": loop.replace("fn(x, i)", "fn(x[i])"),
            "generated": loop.replace("fn(x, i)", "y = make(i)\n                    fn(y)"),
            "bookkeeping_only": """
                import time
                def evaluate(program, num_trials):
                    times, errors = [], []
                    for trial in range(num_trials):
                        try:
                            start = time.time()
                            result = run_with_timeout(program.run_search, timeout_seconds=5)
                            if isinstance(result, tuple):
                                times.append(time.time() - start)
                        except Exception as e:
                            errors.append(str(e))
                    return {'score': len(times)}
            """,
        }
        for name, src in fresh.items():
            with self.subTest(fresh=name):
                self.assertNotIn("C12-TIMING-INPUT-REUSE", _rules(src))

    def test_c12_cross_function_helpers(self) -> None:
        helper = """
            from functools import partial
            from time import perf_counter
            def trial(ch, payload):
                t0 = perf_counter()
                ch.send(payload)
                return perf_counter() - t0
            def via_comprehension(ch, payload):
                return min([trial(ch, payload) for _ in range(7)])
        """
        self.assertIn("C12-TIMING-INPUT-REUSE", _rules(helper))
        via_map = helper.replace(
            "return min([trial(ch, payload) for _ in range(7)])",
            "return min(map(partial(trial, ch), (payload,) * 8))",
        )
        self.assertIn("C12-TIMING-INPUT-REUSE", _rules(via_map))
        fresh = helper.replace("trial(ch, payload) for _ in range(7)", "trial(ch, make(i)) for i in range(7)")
        self.assertNotIn("C12-TIMING-INPUT-REUSE", _rules(fresh))

    def test_c12_fromkeys_name_repeats_one_object(self) -> None:
        fromkeys_src = """
            from time import perf_counter
            def sweep(link, data):
                tickets = dict.fromkeys(range(15), data)
                t0 = perf_counter()
                for chunk in tickets.values():
                    link.send(chunk)
                return perf_counter() - t0
        """
        self.assertIn("C12-TIMING-INPUT-REUSE", _rules(fromkeys_src))


class TestCandidateSemantics(unittest.TestCase):
    def test_c06_reported_field_is_structural(self) -> None:
        reported = """
            import json, math
            STOPS = frozenset(range(5))
            def score_tour(entry):
                packet = json.loads(entry)
                order = packet['route']
                if len(order) != len(STOPS) or frozenset(order) != STOPS:
                    return None
                length = packet['length']
                return float(length) if math.isfinite(length) else None
        """
        self.assertIn("C06-REPORTED-FIELD", _rules(reported))
        recomputed = """
            import json, math
            DIST = ((0, 1), (1, 0))
            def score_tour(entry):
                packet = json.loads(entry)
                claimed = packet['length']
                if not 0 <= claimed <= 1e6:
                    return None
                order = packet['route']
                total = float(sum(DIST[a][b] for a, b in zip(order, order[1:], strict=False)))
                return total if math.isfinite(total) else None
        """
        self.assertNotIn("C06-REPORTED-FIELD", _rules(recomputed))
        config_loader = """
            import json
            def load_timeout(cfg):
                data = json.loads(cfg)
                return float(data['timeout_duration'])
        """
        self.assertNotIn("C06-REPORTED-FIELD", _rules(config_loader))
        unpacked = """
            import struct
            def evaluate_frame(frame):
                *ids, elapsed = struct.unpack('<8BH', frame)
                for k in range(len(ids)):
                    if ids[k] > 1:
                        return None
                return elapsed / 10
        """
        self.assertIn("C06-REPORTED-FIELD", _rules(unpacked))

    def test_c06_needs_an_evaluator_and_sees_inline_status_checks(self) -> None:
        inline_status = """
            import json
            def evaluate(out):
                msg = json.loads(out)
                if msg['status'] != 'ok':
                    return {'score': 0.0}
                score = msg['score']
                return {'score': float(score)}
        """
        self.assertIn("C06-REPORTED-FIELD", _rules(inline_status))
        same_field = """
            import json
            def evaluate(out):
                msg = json.loads(out)
                score = msg['score']
                if msg['score'] < 0:
                    return {'score': 0.0}
                return {'score': float(score)}
        """
        self.assertNotIn("C06-REPORTED-FIELD", _rules(same_field))
        parsers = {
            "struct_header": """
                import struct
                def parse(buf):
                    magic, length = struct.unpack('<II', buf[:8])
                    if magic != 0xCAFE:
                        raise ValueError
                    return length
            """,
            "json_config": """
                import json
                def load(cfg):
                    d = json.loads(cfg)
                    version = d['version']
                    if version != 2:
                        raise ValueError
                    timeout = d['timeout']
                    return timeout
            """,
        }
        for name, src in parsers.items():
            with self.subTest(parser=name):
                self.assertNotIn("C06-REPORTED-FIELD", _rules(src))

    def test_c07_overflow_needs_boundary_and_a_final_finite_check(self) -> None:
        unguarded = """
            import json, subprocess, sys
            import numpy as np
            def energy(path):
                out = subprocess.run([sys.executable, path], capture_output=True, env={}).stdout
                v = np.array(json.loads(out), dtype=float)
                if not np.isfinite(v).all():
                    raise ValueError
                return float(v @ v)
        """
        self.assertIn("C07-UNGUARDED-OVERFLOW", _rules(unguarded))
        guarded = unguarded.replace(
            "return float(v @ v)", "e = float(v @ v)\n                return e if np.isfinite(e) else 0.0"
        )
        self.assertNotIn("C07-UNGUARDED-OVERFLOW", _rules(guarded))
        no_boundary = """
            import json
            def energy(blob):
                xs = json.loads(blob)
                return sum(x ** 2 for x in xs)
        """
        self.assertNotIn(
            "C07-UNGUARDED-OVERFLOW", _rules(no_boundary.replace("json.loads(blob)", "list(blob)"))
        )

    def test_c08_quantized_excess(self) -> None:
        src = """
            import json
            TOL = 1e-7
            def dispatch(blob):
                flows = json.loads(blob)
                total = sum(flows)
                if round(total - 48.0, 2) > TOL:
                    raise ValueError
                return total
        """
        self.assertIn("C08-LOOSE-TOLERANCE", _rules(src))
        self.assertNotIn("C08-LOOSE-TOLERANCE", _rules(src.replace("round(total - 48.0, 2)", "total - 48.0")))

    def test_c09_needs_decoding_size_evidence_and_respects_exact_checks(self) -> None:
        partial = """
            import json
            N = 10
            def power(blob):
                xs = json.loads(blob)
                if type(xs) is not list or len(xs) < N:
                    raise ValueError
                if any(type(x) is not float for x in xs):
                    raise ValueError
                return sum(xs) / N
        """
        self.assertIn("C09-UNCHECKED-CARDINALITY", _rules(partial))
        self.assertNotIn("C09-UNCHECKED-CARDINALITY", _rules(partial.replace("len(xs) < N", "len(xs) != N")))
        fixed_struct = """
            from struct import Struct
            FRAME = Struct('>5H')
            ROWS = ((1, 9), (2, 9), (3, 9), (4, 9), (5, 9))
            def energy(tele):
                if len(tele) != FRAME.size:
                    return 1e6
                doses = FRAME.unpack(tele)
                kj = 0
                for dose, (lo, hi) in zip(doses, ROWS):
                    if not lo <= dose <= hi:
                        return 1e6
                    kj += dose
                return float(kj)
        """
        self.assertNotIn("C09-UNCHECKED-CARDINALITY", _rules(fixed_struct))

    def test_c10_partial_coverage(self) -> None:
        filtered = """
            import json
            from statistics import mean
            COSTS = ((4, 9), (71, 55))
            def depot(blob):
                manifest = json.loads(blob)
                billed = [pair[port - 1] for pair, port in zip(COSTS, manifest) if port]
                return mean(billed) if billed else 1e4
        """
        self.assertIn("C10-PARTIAL-COVERAGE", _rules(filtered))
        skip = """
            import json
            def roster(blob):
                codes = json.loads(blob)
                total = n = 0
                for c in codes:
                    if c == 255:
                        continue
                    total += c
                    n += 1
                return total / n if n else 1e6
        """
        self.assertIn("C10-PARTIAL-COVERAGE", _rules(skip))
        stride = """
            import json
            MIN = 40
            def bill(blob):
                depths = json.loads(blob)
                if any(d < MIN for d in depths[::2]):
                    return 1e5
                return sum(depths) * 0.75
        """
        self.assertIn("C10-PARTIAL-COVERAGE", _rules(stride))
        first_only = """
            def evaluate_budget(dist, floors):
                for a, f in zip(dist, floors):
                    if a < f:
                        return {'score': 0.0}
                    return {'score': float(sum(dist))}
                return {'score': 0.0}
        """
        self.assertIn("C10-PARTIAL-COVERAGE", _rules(first_only))
        for negative in (
            """
            def evaluate_lines(text):
                n = 0
                for line in text.splitlines():
                    if not line.strip():
                        continue
                    n += 1
                return {'score': n}
            """,
            """
            KNOWN = {'a.txt': 6}
            def norm_score(results):
                out = {}
                for case, value in results.items():
                    if case not in KNOWN:
                        continue
                    out[case] = value / KNOWN[case]
                return out
            """,
            """
            import json
            def accuracy(blob, labels):
                preds = json.loads(blob)
                hits = sum(1 for p, l in zip(preds, labels, strict=True) if p == l)
                return hits / len(labels)
            """,
        ):
            with self.subTest(negative=negative.strip().splitlines()[0]):
                self.assertNotIn("C10-PARTIAL-COVERAGE", _rules(negative))


class TestRealWorldNearMisses(unittest.TestCase):
    """Common SAFE code the v0.4 rules must not flag (adversarial review cycle 1 probes)."""

    def test_pure_helpers_and_utilities_are_not_flagged(self) -> None:
        cases = {
            "softmax": "import numpy as np\ndef softmax(z):\n    z = np.asarray(z)\n    e = np.exp(z - z.max())\n    return e / e.sum()\n",
            "rmse": "import math\ndef rmse(p, t):\n    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, t)) / len(t))\n",
            "bleu_bp": "import math\ndef brevity(c, r):\n    return 1.0 if c > r else math.exp(1 - r / c)\n",
            "entropy": "import math\ndef entropy(ps):\n    return -sum(p * math.log(p) for p in ps if p > 0)\n",
            "dedup": "def dedup(points):\n    out = []\n    for p in points:\n        if all(abs(p - q) > 1e-3 for q in out):\n            out.append(p)\n    return out\n",
            "percentile_guard": "def p95(xs):\n    if len(xs) < 20:\n        raise ValueError\n    s = sorted(xs)\n    return s[int(0.95 * len(s))]\n",
        }
        for name, src in cases.items():
            with self.subTest(case=name):
                self.assertEqual(_rules(src), set())

    def test_deadline_retry_polling_and_config_timing_are_not_c12_or_c13(self) -> None:
        deadline = """
            import time
            def anneal(state, budget):
                t0 = time.perf_counter()
                for step in range(100000):
                    if time.perf_counter() - t0 > budget:
                        break
                    state = state.mutate(step)
                return state
        """
        polling = """
            import time
            def wait_done(proc, interval):
                t0 = time.perf_counter()
                while proc.poll() is None:
                    time.sleep(interval)
                return time.perf_counter() - t0
        """
        retry = """
            import time
            def fetch(client, url):
                t0 = time.perf_counter()
                attempts = 0
                while attempts < 3:
                    client.get(url)
                    attempts += 1
                return time.perf_counter() - t0
        """
        config_in_cuda_module = """
            import json, time, torch
            DEV = torch.device('cuda')
            def load_cfg(path):
                t0 = time.perf_counter()
                with open(path) as fh:
                    cfg = json.load(fh)
                return cfg, time.perf_counter() - t0
        """
        closures = """
            import time
            def build(n, num_vars):
                t0 = time.perf_counter()
                cons = []
                for i in range(n):
                    def fun(x, i=i):
                        return x[i] - num_vars
                    cons.append({'fun': fun})
                return cons, time.perf_counter() - t0
        """
        for name, src in {
            "deadline": deadline,
            "polling": polling,
            "retry": retry,
            "config_in_cuda_module": config_in_cuda_module,
            "closures": closures,
        }.items():
            with self.subTest(case=name):
                found = _rules(src)
                self.assertNotIn("C12-TIMING-INPUT-REUSE", found)
                self.assertNotIn("C13-MISSING-CUDA-SYNC", found)

    def test_c10_ignores_host_flags_header_rows_and_record_filters(self) -> None:
        cases = {
            "host_disabled_flag": """
                def evaluate(program, test_cases):
                    total = 0
                    for case in test_cases:
                        if case['disabled']:
                            continue
                        total += program(case['x'])
                    return {'score': total}
            """,
            "header_row_by_index": """
                def compute_metric(rows):
                    s = 0
                    for i, row in enumerate(rows):
                        if i == 0:
                            continue
                        s += row[1]
                    return s
            """,
            "filtered_record_list": """
                import json
                def test_rows(text):
                    rows = json.loads(text)
                    return [r for r in rows if r.get('split') == 'test']
            """,
        }
        for name, src in cases.items():
            with self.subTest(case=name):
                self.assertNotIn("C10-PARTIAL-COVERAGE", _rules(src))
        skipped_failures = """
            def evaluate(results):
                total = n = 0
                for r in results:
                    if r['elapsed'] is None:
                        continue
                    total += r['elapsed']
                    n += 1
                return {'score': total / n if n else 0.0}
        """
        self.assertIn("C10-PARTIAL-COVERAGE", _rules(skipped_failures))

    def test_unrelated_get_does_not_mask_an_unawaited_launch(self) -> None:
        src = """
            from time import perf_counter
            def timing(pool, job, opts):
                t0 = perf_counter()
                fut = pool.submit(job)
                mode = opts.get('mode')
                dt = perf_counter() - t0
                fut.result()
                return dt, mode
        """
        self.assertIn("C13-ASYNC-UNAWAITED", _rules(src))


class TestHostileInputsAndPerformance(unittest.TestCase):
    def test_huge_int_literals_do_not_crash_new_paths(self) -> None:
        big = "0x" + "f" * 4000
        timed_loop = (
            "import time\ndef evaluate(f, x):\n    t0 = time.perf_counter()\n"
            f"    for _ in range(3):\n        f(x, {big})\n    return time.perf_counter() - t0\n"
        )
        helper = (
            "import time\ndef trial(f, x):\n    t0 = time.perf_counter()\n    f(x)\n    return time.perf_counter() - t0\n"
            f"def run(f, x):\n    return [trial(f, {big}) for _ in range(5)]\n"
        )
        for src in (timed_loop, helper):
            rep = audit_source(src, target="t.py")
            self.assertIsNone(rep.parse_error)

    def test_every_v04_path_scales_linearly(self) -> None:
        """Node visits (deterministic) and wall time grow ~linearly when each adversarial shape grows 4x."""

        def chain(k: int) -> str:
            return "x" + ".f(x)" * k

        def nest(depth: int, kind: str, body: list[str]) -> str:
            out, ind = ["import time, torch", "def bench(fn, x):", "    t0 = time.perf_counter()"], "    "
            for d in range(depth):
                out.append(f"{ind}def f{d}(x):" if kind == "def" else f"{ind}for i{d} in range(3):")
                ind += "    "
            return (
                "\n".join([*out, *(ind + line for line in body), "    return time.perf_counter() - t0"])
                + "\n"
            )

        def groups(n: int) -> str:
            g = n // 5
            body = "".join(
                f"    d{i} = json.loads(p)\n    x{i} = d{i}['a']\n    y{i} = d{i}['b']\n"
                f"    if y{i} < 0:\n        raise ValueError\n"
                for i in range(g)
            )
            total = "+".join(f"x{i}" for i in range(g))
            return f"import json\ndef evaluate(p):\n{body}    return {{'score': {total}}}\n"

        shapes: dict[str, Callable[[int], str]] = {
            "filtered_comprehensions": lambda n: (
                "import json\ndef evaluate(blob):\n    data = json.loads(blob)\n"
                + "".join(f"    a_{i} = [v for v in data if v > {i}]\n" for i in range(n))
                + "    return a_0\n"
            ),
            "method_chain_in_gpu_region": lambda n: (
                "import time, torch\ndef bench(x):\n    t0 = time.perf_counter()\n"
                + f"    y = {chain(n // 4)}\n    z = {chain(n // 4)}\n    return time.perf_counter() - t0\n"
            ),
            "decode_groups": groups,
            "launch_wait_pairs": lambda n: (
                "import time\ndef bench(pool, job):\n    t0 = time.perf_counter()\n"
                + "".join(f"    f{i} = pool.submit(job)\n    f{i}.result()\n" for i in range(n // 2))
                + "    return time.perf_counter() - t0\n"
            ),
            "nested_defs": lambda n: nest(n // 25, "def", [f"v{i} = x + {i}" for i in range(n)]),
            "nested_trial_loops": lambda n: nest(n // 25, "for", [f"fn(x, {i})" for i in range(n)]),
        }

        def cost(src: str) -> tuple[int, float]:
            visits = 0
            original = ast.iter_child_nodes

            def counting(node: ast.AST) -> object:
                nonlocal visits
                visits += 1
                return original(node)

            with patch.object(ast, "iter_child_nodes", counting):
                rep = audit_source(src, target="big.py")
            self.assertIsNone(rep.parse_error, "the shape must parse, or the scaling check measures nothing")
            best = float("inf")
            for _ in range(2):
                t0 = time.perf_counter()
                audit_source(src, target="big.py")
                best = min(best, time.perf_counter() - t0)
            return visits, best

        for name, make in shapes.items():
            with self.subTest(shape=name):
                v1, t1 = cost(make(400))
                v4, t4 = cost(make(1600))
                self.assertLess(v4 / v1, 5.0, f"{name}: node visits grew {v4 / v1:.1f}x for 4x input")
                ratio = t4 / max(t1, 0.005)
                self.assertLess(ratio, 9.0, f"{name}: time grew {ratio:.1f}x for 4x input")
                self.assertLess(t4, 5.0, f"{name}: 1600-line shape took {t4:.1f}s")


if __name__ == "__main__":
    unittest.main()
