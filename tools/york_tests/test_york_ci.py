# Licensed under the Apache License, Version 2.0; see LICENSE.txt.
"""Offline regression tests for the compatibility monitor's failure semantics."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

SPEC = importlib.util.spec_from_file_location("york_ci", Path(__file__).parents[1] / "york_ci.py")
CI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CI)


class YorkCITests(unittest.TestCase):
    """No network, GPU, or IBM account is used by these tests."""

    @staticmethod
    def needs(target="windows"):
        names = ["inventory", "static-review", "modular-install", "nature-driver"]
        names += ["windows-native"] if target == "windows" else ["cpu-compatibility", "cuda-wheel"]
        return {name: {"result": "success"} for name in names}

    def successful_evidence(self, directory, target="windows"):
        path = Path(directory)
        system = "Windows" if target == "windows" else "Linux"
        label = "windows-2022" if target == "windows" else "ubuntu-24.04"
        packages = CI.PACKAGES if target == "windows" else CI.LINUX_PACKAGES
        inventory = {
            "target": target,
            "packages": {name: {"version": "1.0.0"} for name in packages},
        }
        if target == "linux":
            inventory["runtime310"] = "0.9.0"
        CI.write_json(path / "inventory.json", inventory)
        for minor in [12] if target == "windows" else range(10, 16):
            CI.write_json(
                path / f"smoke-3.{minor}.json",
                {
                    "status": "passed",
                    "device": "CPU",
                    "tests": ["statevector shots and device metadata"],
                    "aer_distribution": (
                        "qiskit-aer-york-compat" if target == "windows" else "qiskit-aer-york-rev"
                    ),
                    "platform": {
                        "system": system,
                        "machine": "AMD64" if target == "windows" else "x86_64",
                    },
                    "python": f"3.{minor}.0",
                    "versions": {
                        "qiskit": "1.0.0",
                        "qiskit-ibm-runtime": "0.9.0" if minor == 10 else "1.0.0",
                        **(
                            {"qiskit-aer-york-runtime": "0.17.2.post2.dev3"}
                            if target == "windows"
                            else {}
                        ),
                    },
                },
            )
        if target == "windows":
            CI.write_json(
                path / "windows-regressions.json",
                {
                    "passed": True,
                    "source_commit": CI.os.environ.get("GITHUB_SHA"),
                    "tests_run": sum(CI.WINDOWS_REGRESSIONS.values()),
                    "skipped": 0,
                    "successes": CI.WINDOWS_REGRESSIONS,
                },
            )
            common = dict(
                bell={"00": 64, "11": 64},
                grover="11",
                vqe=-1.0,
                qaoa="01",
                sampler_qnn=[[1, 0], [0, 1]],
                sqd=-2,
            )
            research = {
                "counts": {"00": 128, "11": 384},
                "expectation": -0.5,
                "metadata": dict(
                    engine="density_matrix",
                    method="density_matrix",
                    branch_groups=2,
                    device="CPU",
                    sampling_device="CPU",
                    observable_device="CPU",
                ),
            }
            CI.write_json(
                path / "windows-default.json",
                {
                    "passed": True,
                    "system": system,
                    "machine": "AMD64",
                    "python": "3.12.10",
                    "source_commit": CI.os.environ.get("GITHUB_SHA"),
                    "aer_mode": "light",
                    "aer_packages": [],
                    "versions": {
                        "qiskit-aer-york-" + key: "0.4.0"
                        for key in ("core", "qiskit", "statevector")
                    },
                    "checks": {"york_statevector": common, "york_research": research},
                },
            )
            CI.write_json(
                path / "windows-native.json",
                {
                    "passed": True,
                    "system": system,
                    "machine": "AMD64",
                    "python": "3.12.10",
                    "source_commit": CI.os.environ.get("GITHUB_SHA"),
                    "features": ["algorithms", "ml", "chemistry", "runtime", "sqd"],
                    "aer_mode": "york",
                    "aer_packages": ["qiskit-aer-york-compat", "qiskit-aer-york-runtime"],
                    "versions": {
                        "qiskit-aer-york-compat": "0.4.0",
                        "qiskit-aer-york-runtime": "0.17.2.post2.dev3",
                        "qiskit": "1.0.0",
                        "qiskit-ibm-runtime": "1.0.0",
                    },
                    "checks": {
                        "york_statevector": common,
                        "york_research": research,
                        "york_aer": dict(common, runtime_local={"00": 64, "11": 64}),
                        "native_pyscf": -1.116998996754004,
                    },
                },
            )
        else:
            CI.write_json(path / "gpu-wheel.json", {"name": "qiskit-aer-york-rev-gpu"})
        CI.write_json(
            path / f"modular-{label}.json",
            {
                "passed": True,
                "label": label,
                "core_dependencies": [],
                "native_aer_installed": False,
                "nature_without_pyscf": True,
                "array_transport": True,
            },
        )
        CI.write_json(
            path / "nature-native.json",
            {
                "passed": True,
                "runtime": "native",
                "controller_system": system,
                "worker_platform": {
                    "system": system,
                    "machine": "AMD64" if target == "windows" else "x86_64",
                },
                "native_aer_installed": False,
                "array_transport": True,
                "binary_matches_fcidump": True,
                "rohf_spin_verified": True,
            },
        )
        CI.write_json(
            path / f"data-{label}.json",
            {
                "passed": True,
                "platform_system": system,
                "array_views_share_payload": True,
            },
        )

    def test_default_report_needs_only_windows_and_mandatory_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.successful_evidence(path)
            jobs = self.needs()
            jobs.update(
                {"cpu-compatibility": {"result": "skipped"}, "cuda-wheel": {"result": "skipped"}}
            )
            report = CI.make_report(path, jobs)
            self.assertTrue(report["passed"], report["body"])
            self.assertIn("Windows x64 algorithm preset", report["body"])
            self.assertIn("Windows native regressions:", report["body"])
            self.assertNotIn("CUDA packaging", report["body"])
            for state in ("skipped", "cancelled", "abandoned", "failure"):
                jobs["windows-native"] = {"result": state}
                self.assertFalse(CI.make_report(path, jobs)["passed"])

    def test_missing_windows_artifact_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for filename in (
                "smoke-3.12.json",
                "modular-windows-2022.json",
                "data-windows-2022.json",
                "nature-native.json",
                "windows-native.json",
                "windows-default.json",
                "windows-regressions.json",
            ):
                with self.subTest(filename=filename):
                    self.successful_evidence(path)
                    (path / filename).unlink()
                    self.assertFalse(CI.make_report(path, self.needs())["passed"])

    def test_reject_wrong_platform_or_incomplete_windows_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for filename, keys, value in [
                ("inventory.json", ("target",), "linux"),
                ("nature-native.json", ("worker_platform", "system"), "Linux"),
                ("nature-native.json", ("worker_platform", "machine"), "ARM64"),
                ("nature-native.json", ("runtime",), "wsl"),
                ("data-windows-2022.json", ("platform_system",), "Linux"),
                ("smoke-3.12.json", ("platform", "system"), "Linux"),
                ("smoke-3.12.json", ("platform", "machine"), "arm64"),
                ("smoke-3.12.json", ("versions", "qiskit"), "0.1.0"),
                ("smoke-3.12.json", ("versions", "qiskit-ibm-runtime"), "0.9.0"),
                ("smoke-3.12.json", ("status",), "failed"),
                ("smoke-3.12.json", ("tests",), []),
                ("smoke-3.12.json", ("aer_distribution",), "qiskit-aer"),
                ("windows-native.json", ("source_commit",), "stale"),
                ("windows-native.json", ("system",), "Linux"),
                ("windows-native.json", ("checks", "york_aer"), {"grover": "11"}),
                ("windows-native.json", ("checks", "york_statevector"), {}),
                ("windows-native.json", ("passed",), False),
                ("windows-native.json", ("aer_packages",), ["qiskit-aer"]),
                ("windows-default.json", ("versions", "qiskit-aer"), "0.18.4"),
                ("windows-default.json", ("aer_mode",), "upstream"),
                ("windows-default.json", ("checks",), {}),
                ("windows-default.json", ("checks", "york_research", "expectation"), 0.5),
                (
                    "windows-native.json",
                    ("checks", "york_research", "metadata", "engine"),
                    "native-aer",
                ),
                ("windows-native.json", ("checks", "york_research", "counts"), {"11": 512}),
                ("windows-regressions.json", ("passed",), False),
                ("windows-regressions.json", ("source_commit",), "stale"),
                ("windows-regressions.json", ("skipped",), 1),
                ("windows-regressions.json", ("tests_run",), 0),
                ("windows-regressions.json", ("successes",), {}),
                ("modular-windows-2022.json", ("nature_without_pyscf",), False),
            ]:
                with self.subTest(filename=filename, keys=keys):
                    self.successful_evidence(path)
                    file = path / filename
                    record = json.loads(file.read_text(encoding="utf-8"))
                    node = record
                    for key in keys[:-1]:
                        node = node[key]
                    node[keys[-1]] = value
                    CI.write_json(file, record)
                    self.assertFalse(CI.make_report(path, self.needs())["passed"])

    def test_unrelated_passes_cannot_replace_missing_regressions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.successful_evidence(path)
            file = path / "windows-regressions.json"
            record = json.loads(file.read_text(encoding="utf-8"))
            counts = record["successes"]
            counts["unrelated"] = counts.pop("test_shot_branch_pruning")
            CI.write_json(file, record)
            self.assertFalse(CI.make_report(path, self.needs())["passed"])

    def test_linux_diagnostics_need_their_own_matrix_and_cuda_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.successful_evidence(path, "linux")
            needs = self.needs("linux")
            self.assertTrue(CI.make_report(path, needs, "linux")["passed"])
            self.assertFalse(CI.make_report(path, self.needs())["passed"])
            for filename in ("gpu-wheel.json", "smoke-3.10.json", "smoke-3.13.json"):
                (path / filename).unlink()
                self.assertFalse(CI.make_report(path, needs, "linux")["passed"])
                self.successful_evidence(path, "linux")

    def test_stable_selection_excludes_prerelease_yanked_and_empty(self):
        releases = {
            "2.5.2": [{"yanked": False}],
            "3.0.0rc1": [{"yanked": False}],
            "2.9.0": [{"yanked": True}],
            "2.6.0": [],
            "garbage": [{}],
        }
        self.assertEqual(CI.latest_stable(releases), "2.5.2")

    def test_windows_inventory_independent_of_linux_runtime_and_cuda(self):
        def fetch(url):
            if "qiskit-aer-gpu" in url:
                self.fail("Windows inventory requested a Linux-only GPU package")
            return {
                "releases": {"1.0.0": [{"requires_python": ">=3.11"}]},
                "info": {"requires_python": ">=3.11"},
            }

        with patch.object(CI, "fetch_json", side_effect=fetch):
            result = CI.inventory()
        self.assertEqual(result["target"], "windows")
        self.assertNotIn("runtime310", result)
        self.assertEqual(result["packages"]["qiskit-ibm-runtime"]["version"], "1.0.0")

    def test_no_stable_release_fails(self):
        with self.assertRaises(ValueError):
            CI.latest_stable({"3.0.0.dev1": [{}]})

    def test_runtime_310_uses_latest_eligible_file(self):
        releases = {
            "0.52.0": [{}],
            "0.52.1": [{"requires_python": ">=3.10"}],
            "0.53.0": [{"requires_python": ">=3.11"}, {"yanked": True}],
            "0.54.0rc1": [{"requires_python": ">=3.10"}],
        }
        self.assertEqual(CI.latest_stable(releases), "0.53.0")
        self.assertEqual(CI.latest_stable(releases, "3.10"), "0.52.1")
        with self.assertRaises(ValueError):
            CI.latest_stable({"0.53.0": releases["0.53.0"]}, "3.10")

    def test_linux_runtime_and_benchmark_evidence(self):
        needs = self.needs("linux")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.successful_evidence(path, "linux")
            first = CI.make_report(path, needs, "linux")
            self.assertTrue(first["passed"])
            self.assertIn("IBM Runtime 0.9.0", first["body"])
            benchmark = path / "data-ubuntu-24.04.json"
            record = json.loads(benchmark.read_text(encoding="utf-8"))
            record.update(median_seconds={"decode": 0.1}, python_tracked_peak_bytes={"decode": 99})
            CI.write_json(benchmark, record)
            self.assertEqual(
                first["fingerprint"], CI.make_report(path, needs, "linux")["fingerprint"]
            )
            for minor, wrong in [(10, "1.0.0"), (11, "0.9.0")]:
                smoke = path / f"smoke-3.{minor}.json"
                result = json.loads(smoke.read_text(encoding="utf-8"))
                result["versions"]["qiskit-ibm-runtime"] = wrong
                CI.write_json(smoke, result)
                self.assertFalse(CI.make_report(path, needs, "linux")["passed"])
                self.successful_evidence(path, "linux")

    def test_metadata_rejects_missing_cuda_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "test.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("qiskit_aer/VERSION.txt", "0.17.2.post1.dev0")
                archive.writestr(
                    "york.dist-info/METADATA",
                    "Name: qiskit-aer-york-rev-gpu\nVersion: 0.17.2.post1.dev0\nRequires-Dist: qiskit\n",
                )
            with self.assertRaisesRegex(ValueError, "Missing CUDA"):
                CI.check_wheel(wheel, True)

    def test_correct_gpu_identity_and_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "test.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("qiskit_aer/VERSION.txt", "0.17.2.post1.dev0")
                archive.writestr(
                    "york.dist-info/METADATA",
                    "Name: qiskit-aer-york-rev-gpu\nVersion: 0.17.2.post1.dev0\nRequires-Dist: qiskit\n"
                    + "".join(f"Requires-Dist: {name}\n" for name in CI.CUDA_REQUIREMENTS),
                )
            self.assertTrue(CI.check_wheel(wheel, True)["cuda_dependencies"])

    def test_report_never_claims_gpu_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            self.successful_evidence(directory)
            report = CI.make_report(Path(directory), self.needs())
        self.assertTrue(report["passed"])
        self.assertIn("GPU execution: NOT TESTED", report["body"])

    def test_missing_jobs_or_evidence_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertFalse(CI.make_report(path, self.needs())["passed"])
            self.successful_evidence(path)
            self.assertFalse(CI.make_report(path, {})["passed"])

    def test_report_fingerprint_is_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            CI.write_json(path / "inventory.json", {"checked_at": "first", "packages": {}})
            first = CI.make_report(path, {})["fingerprint"]
            CI.write_json(path / "inventory.json", {"checked_at": "second", "packages": {}})
            self.assertEqual(first, CI.make_report(path, {})["fingerprint"])

    def test_cpu_wheel_rejects_accelerator_dependencies_from_other_cuda_versions(self):
        for dependency in ("nvidia-cuda-runtime-cu11", "cuquantum-cu13", "custatevec-cu12"):
            with self.subTest(dependency=dependency), tempfile.TemporaryDirectory() as directory:
                wheel = Path(directory) / "test.whl"
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr("qiskit_aer/VERSION.txt", "0.17.2.post1.dev0")
                    archive.writestr(
                        "york.dist-info/METADATA",
                        "Name: qiskit-aer-york-rev\nVersion: 0.17.2.post1.dev0\nRequires-Dist: qiskit\n"
                        + f"Requires-Dist: {dependency}\n",
                    )
                with self.assertRaisesRegex(ValueError, "accelerator packages"):
                    CI.check_wheel(wheel, False)

    def test_source_change_updates_failure_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with patch.dict(CI.os.environ, {"GITHUB_SHA": "first"}):
                first = CI.make_report(path, {})["fingerprint"]
            with patch.dict(CI.os.environ, {"GITHUB_SHA": "second"}):
                self.assertNotEqual(first, CI.make_report(path, {})["fingerprint"])


if __name__ == "__main__":
    unittest.main()
