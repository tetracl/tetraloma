"""CPU runner regressions. No Rust build or Linux affinity support needed."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "cpu-processes.py"
spec = importlib.util.spec_from_file_location("runner", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Groups(unittest.TestCase):
    def test_disjoint_cores_before_smt_and_shared_budget(self):
        cores = list(range(64))
        groups = runner.cpu_groups(cores, lambda i: i % 32, 4)
        self.assertEqual([len(group) for group in groups], [4] * 4)
        self.assertEqual(len({i % 32 for group in groups for i in group}), 16)
        self.assertEqual(len(runner.cpu_groups(cores, str, 2)), 2)
        self.assertEqual(len(runner.cpu_groups(cores, str, 16)), 4)
        self.assertLessEqual(len(runner.cpu_groups(cores[:7], str, 4)), 1)

    def test_unknown_listing_is_not_discarded(self):
        for listing in ["", "unknown", "x: benchmark", "foo: test\nfoo: test", "-x: test"]:
            self.assertIsNone(runner.test_names(listing))

    def test_selection(self):
        # Exercise the shell command construction without a Rust build.
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            cargo = Path(tmp) / "cargo"
            cargo.write_text("""#!/bin/sh
echo '{"workspace_members":["d"],"packages":[{"id":"d","name":"tetraloma-device"},{"id":"c","name":"cubecl"}],"resolve":{"nodes":[{"id":"d","dependencies":["c"]},{"id":"c","dependencies":[]}]}}'
""")
            cargo.chmod(0o755)
            env = dict(os.environ, PATH=tmp+os.pathsep+os.environ['PATH'],
                       TETRALOMA_TEST_DEVICE='cpu', TETRALOMA_CPU_TEST_THREADS='1',
                       TETRALOMA_REMOTE_CPU='1', RUST_TEST_THREADS='4', CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER='')
            def command(*args):
                return subprocess.check_output(
                    [str(SCRIPT.parent / "test-cpu.sh"), "--dry-run", *args],
                    env=env, text=True, stderr=subprocess.STDOUT)
            build, tests, docs = command("-p", "tetraloma-device").splitlines()
            self.assertEqual(build, "+ cargo test -p tetraloma-device --no-run")
            self.assertIn("cpu-processes.py", tests)
            self.assertTrue(tests.endswith("cargo test -p tetraloma-device --tests -- --test-threads=1"))
            self.assertEqual(docs, "+ cargo test -p tetraloma-device --doc -- --test-threads=1")
            env["RUST_TEST_THREADS"] = "1"
            self.assertNotIn("cpu-processes.py", command())
            env["RUST_TEST_THREADS"] = "4"
            self.assertNotIn("cpu-processes.py", command("--", "simd::"))
            self.assertNotIn("cpu-processes.py", command("--doc"))
            env["TETRALOMA_REMOTE_CPU"] = "0"
            self.assertNotIn("cpu-processes.py", command())

    def test_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Simulate taskset and record the assigned CPUs in each test process.
            tool = root / "taskset"
            tool.write_text('#!/bin/sh\n[ "$1" = "-c" ] || exit 42\nexport MASK="$2"\nshift 2\nexec "$@"\n')
            tool.chmod(0o755)
            binary = root / "integration-1234567890abcdef"
            binary.write_text("""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
if '--list' in sys.argv:
    for i in range(37):
        print(f'm::case_{i}: test')
elif '--exact' in sys.argv:
    assert '--test-threads=1' in sys.argv
    Path(os.environ['MASK']).write_text(' '.join(a for a in sys.argv if a.startswith('m::')))
    for _ in range(500):
        if len(list(Path('.').glob('*,*'))) == 4:
            break
        time.sleep(.01)
    else:
        sys.exit(43)
    if 'm::case_2' in sys.argv:
        sys.exit(int(os.getenv('FAIL_CODE', '0')))
else:
    Path('serial').write_text(' '.join(sys.argv[1:]))
""")
            binary.chmod(0o755)
            env = dict(os.environ, PATH=tmp+os.pathsep+os.environ['PATH'])
            cmd = [str(binary), '--test-threads=1']
            with patch.dict(os.environ, env), patch.object(runner, 'available_groups', return_value=[list(range(i,i+4)) for i in range(0,16,4)]):
                old = os.getcwd()
                try:
                    os.chdir(root)
                    self.assertEqual(runner.run(cmd), 0)
                    groups = list(root.glob('*,*'))
                    self.assertEqual(len(groups), 4)
                    self.assertCountEqual(
                        [name for g in groups for name in g.read_text().split()],
                        [f'm::case_{i}' for i in range(37)])
                    os.environ['FAIL_CODE'] = '101'
                    self.assertEqual(runner.run(cmd), 101)
                    with patch.object(runner, 'serial', return_value=9) as serial:
                        for args in [cmd + ['--ignored'], cmd + ['m::'], ['other', '--test-threads=1'], [str(binary), '--test-threads=2']]:
                            self.assertEqual(runner.run(args), 9)
                            serial.assert_called_with(args)
                        with patch.object(runner, 'available_groups', return_value=[]):
                            self.assertEqual(runner.run(cmd), 9)
                finally:
                    os.chdir(old)


if __name__ == "__main__":
    unittest.main()
