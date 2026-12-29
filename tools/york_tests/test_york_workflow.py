# Licensed under the Apache License, Version 2.0; see LICENSE.txt.
"""Regression coverage for the hosted installed-wheel execution environment."""

from pathlib import Path
import unittest


class YorkWorkflowTests(unittest.TestCase):
    def test_retarget_and_installed_windows_regressions(self):
        workflow = (
            Path(__file__).parents[2] / ".github/workflows/york-compatibility.yml"
        ).read_text(encoding="utf-8")
        trigger = workflow.split("\n  pull_request:\n", 1)[1].split("\n\n", 1)[0]
        self.assertIn("types: [opened, synchronize, reopened, edited]", trigger)
        windows = workflow.split("\n  windows-native:\n", 1)[1].split("\n  cuda-wheel:\n", 1)[0]
        self.assertIn(
            r".\.venv-york\Scripts\python.exe -I tools/york_ci.py windows-regressions", windows
        )
        self.assertIn("            artifacts/windows-regressions.json", windows)

    def test_non_windows_builds_require_explicit_dispatch(self):
        workflow = (
            Path(__file__).parents[2] / ".github/workflows/york-compatibility.yml"
        ).read_text(encoding="utf-8")
        self.assertNotIn("macos-", workflow.lower())
        self.assertIn("default: windows", workflow)
        for job in ("cpu-compatibility", "cuda-wheel"):
            block = workflow.split(f"\n  {job}:\n", 1)[1].split("    steps:", 1)[0]
            self.assertIn(
                "if: github.event_name == 'workflow_dispatch' && inputs.target == 'linux'", block
            )

    def test_cpu_job_reserves_static_tls_before_python_starts(self):
        """Qiskit 2.6/Python 3.15 otherwise exhaust TLS before libgomp loads."""
        workflow = (
            Path(__file__).parents[2] / ".github/workflows/york-compatibility.yml"
        ).read_text(encoding="utf-8")
        cpu_job = workflow.split("\n  cpu-compatibility:\n", 1)[1].split("\n  cuda-wheel:\n", 1)[0]
        environment = cpu_job.split("\n    env:\n", 1)[1].split("\n    steps:\n", 1)[0]
        self.assertIn("\n      GLIBC_TUNABLES: glibc.rtld.optional_static_tls=4096", environment)


if __name__ == "__main__":
    unittest.main()
