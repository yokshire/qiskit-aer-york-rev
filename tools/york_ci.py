# Licensed under the Apache License, Version 2.0; see LICENSE.txt.
"""Release inventory, wheel metadata checks, and deterministic York CI reports."""

import argparse
from datetime import datetime, timezone
from email.parser import Parser
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import unittest
import urllib.request
import zipfile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

PACKAGES = ("qiskit", "qiskit-ibm-runtime", "qiskit-aer")
LINUX_PACKAGES = (*PACKAGES, "qiskit-aer-gpu")
# A successful but empty discovery (or a skipped optional dependency) is not
# evidence that these previously separate York repairs work together.
WINDOWS_REGRESSIONS = {
    "test_backend_executor_option": 3,
    "test_classical_conditions": 4,
    "test_configuration_serialization": 1,
    "test_extended_stabilizer_phase": 3,
    "test_instruction_identity": 5,
    "test_kraus_convergence": 2,
    "test_mps_instance_settings": 3,
    "test_mps_truncation": 1,
    "test_noise_conversion_errors": 1,
    "test_noise_transformation_psd": 1,
    "test_sampler_v2_errors": 4,
    "test_shot_branch_pruning": 2,
}
CUDA_REQUIREMENTS = {
    "nvidia-cuda-runtime-cu12",
    "nvidia-nvjitlink-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cusolver-cu12",
    "nvidia-cusparse-cu12",
    "cuquantum-cu12",
}


def latest_stable(releases, python=None):
    """Select an actual, non-yanked stable release, not an older pip fallback."""
    candidates = []
    for text, files in releases.items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if not version.is_prerelease and not version.is_devrelease:
            if any(
                not entry.get("yanked", False)
                and (python is None or python in SpecifierSet(entry.get("requires_python") or ""))
                for entry in files
            ):
                candidates.append(version)
    if not candidates:
        raise ValueError("No non-yanked stable release found")
    return str(max(candidates))


def fetch_json(url):
    """Use public PyPI metadata only; no credentials are read or transmitted."""
    request = urllib.request.Request(url, headers={"User-Agent": "qiskit-aer-york-rev-ci"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def inventory(target="windows"):
    """Resolve exact stable versions before creating the compatibility matrix."""
    packages = {}
    result = {"packages": packages, "target": target}
    for name in LINUX_PACKAGES if target == "linux" else PACKAGES:
        index = fetch_json(f"https://pypi.org/pypi/{name}/json")
        version = latest_stable(index["releases"])
        if target == "linux" and name == "qiskit-ibm-runtime":
            result["runtime310"] = latest_stable(index["releases"], python="3.10")
        release = fetch_json(f"https://pypi.org/pypi/{name}/{version}/json")
        packages[name] = {
            "version": version,
            "requires_python": release["info"].get("requires_python"),
        }
    result["checked_at"] = datetime.now(timezone.utc).isoformat()
    if target == "linux":
        result["upstream_gpu_version_matches_cpu"] = (
            packages["qiskit-aer"]["version"] == packages["qiskit-aer-gpu"]["version"]
        )
    return result


def check_wheel(wheel, gpu, split=False):
    """Inspect this distribution, not a wheel downloaded from upstream PyPI."""
    with zipfile.ZipFile(wheel) as archive:
        metadata_files = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_files) != 1:
            raise ValueError("Expected exactly one distribution METADATA file")
        metadata = Parser().parsestr(archive.read(metadata_files[0]).decode("utf-8"))
        namespace = "qiskit_aer_york_runtime" if split else "qiskit_aer"
        if split and (gpu or any(n.startswith("qiskit_aer/") for n in archive.namelist())):
            raise ValueError("Expected a CPU-only York runtime without the legacy namespace")
        source_version = archive.read(f"{namespace}/VERSION.txt").decode("utf-8").strip()
    expected_name = "qiskit-aer-york-rev-gpu" if gpu else "qiskit-aer-york-rev"
    if split:
        expected_name = "qiskit-aer-york-runtime"
    if canonicalize_name(metadata["Name"]) != expected_name:
        raise ValueError(f"Wrong distribution identity: {metadata['Name']}")
    if Version(metadata["Version"]) != Version(source_version):
        raise ValueError("Wheel and import-package version metadata disagree")
    requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
    names = {canonicalize_name(requirement.name) for requirement in requirements}
    if gpu and not CUDA_REQUIREMENTS.issubset(names):
        raise ValueError(f"Missing CUDA dependencies: {sorted(CUDA_REQUIREMENTS - names)}")
    accelerator_names = {
        name
        for name in names
        if name.startswith(("nvidia-", "cuquantum", "custatevec", "cutensornet", "rocm-"))
    }
    if not gpu and accelerator_names:
        raise ValueError(
            f"CPU wheel unexpectedly requires accelerator packages: {sorted(accelerator_names)}"
        )
    if "qiskit" not in names or "qiskit-aer" in names or "qiskit-aer-gpu" in names:
        raise ValueError("Incorrect Qiskit/Aer distribution dependencies")
    return {"name": metadata["Name"], "version": metadata["Version"], "cuda_dependencies": gpu}


def write_json(path, value):
    """Write generated evidence without modifying source files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def complete_regressions(result):
    """Require the installed-wheel tests, not just successful CI job exits."""
    counts = result.get("successes", {})
    return (
        result.get("passed") is True
        and result.get("source_commit") == os.environ.get("GITHUB_SHA")
        and result.get("skipped") == 0
        and isinstance(counts, dict)
        and all(type(value) is int and value >= 0 for value in counts.values())
        and result.get("tests_run") == sum(counts.values())
        and all(counts.get(name, 0) >= minimum for name, minimum in WINDOWS_REGRESSIONS.items())
    )


def windows_regressions(output):
    """Run the native regressions outside the checkout's import path."""
    if sys.platform != "win32" or not sys.flags.isolated:
        raise RuntimeError("Use the Windows wheel environment's python -I")
    import qiskit_aer

    owners = importlib.metadata.packages_distributions().get("qiskit_aer", [])
    if [canonicalize_name(name) for name in owners] != ["qiskit-aer-york-compat"]:
        raise RuntimeError(f"Expected the installed York CPU wheel alone, found {owners}")
    if not Path(qiskit_aer.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("York must be imported from the isolated environment")

    class RegressionResult(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            name = test.__class__.__module__
            successes[name] = successes.get(name, 0) + 1

    successes = {}
    tests = Path(__file__).resolve().parents[1] / "test" / "york"
    suite = unittest.TestLoader().discover(str(tests))
    result = unittest.TextTestRunner(verbosity=2, resultclass=RegressionResult).run(suite)
    evidence = {
        "passed": result.wasSuccessful(),
        "source_commit": os.environ.get("GITHUB_SHA"),
        "tests_run": result.testsRun,
        "skipped": len(result.skipped),
        "successes": successes,
    }
    evidence["passed"] = complete_regressions(evidence)
    write_json(output, evidence)
    if not evidence["passed"]:
        raise RuntimeError(f"Windows regression coverage failed or incomplete: {evidence}")


def research_passed(result):
    """Check the mixed-state and feedback evidence independently of the job exit."""
    check = result.get("checks", {}).get("york_research", {})
    counts = check.get("counts", {})
    details = check.get("metadata", {})
    value = check.get("expectation")
    return (
        isinstance(counts, dict)
        and set(counts) == {"00", "11"}
        and all(type(n) is int and n > 0 for n in counts.values())
        and sum(counts.values()) == 512
        and abs(counts["11"] / 512 - 0.75) <= 0.1
        and type(value) in (float, int)
        and abs(value + 0.5) < 1e-10
        and details.get("method") == "density_matrix"
        and details.get("engine") == "density_matrix"
        and details.get("branch_groups") == 2
        and all(
            details.get(name) == "CPU"
            for name in ("device", "sampling_device", "observable_device")
        )
    )


def windows_default_passed(result):
    """No Aer import owner or C++ runtime is allowed in the default environment."""
    versions = result.get("versions", {})
    return (
        result.get("passed") is True
        and result.get("system") == "Windows"
        and result.get("machine", "").lower() in {"amd64", "x86_64"}
        and result.get("python", "").startswith("3.12.")
        and result.get("source_commit") == os.environ.get("GITHUB_SHA")
        and result.get("aer_mode") == "light"
        and research_passed(result)
        and result.get("aer_packages") == []
        and not (
            {
                "qiskit-aer",
                "qiskit-aer-gpu",
                "qiskit-aer-york-rev",
                "qiskit-aer-york-runtime",
                "qiskit-aer-york-compat",
            }
            & versions.keys()
        )
        and all(
            versions.get("qiskit-aer-york-" + name) for name in ("core", "qiskit", "statevector")
        )
        and {"bell", "grover", "vqe", "qaoa"}.issubset(
            result.get("checks", {}).get("york_statevector", {})
        )
    )


def windows_algorithms_passed(result):
    """Require the Windows preset to exercise both York engines with this checkout."""
    checks = result.get("checks", {})
    features = {"algorithms", "ml", "chemistry", "runtime", "sqd"}
    algorithms = {"bell", "grover", "vqe", "qaoa", "sampler_qnn", "sqd"}
    return (
        result.get("passed") is True
        and result.get("system") == "Windows"
        and result.get("machine", "").lower() in {"amd64", "x86_64"}
        and result.get("python", "").startswith("3.12.")
        and result.get("source_commit") == os.environ.get("GITHUB_SHA")
        and features.issubset(result.get("features", []))
        and all(
            result.get("versions", {}).get(package)
            for package in (
                "qiskit",
                "qiskit-ibm-runtime",
                "qiskit-aer-york-compat",
                "qiskit-aer-york-runtime",
            )
        )
        and result.get("aer_mode") == "york"
        and research_passed(result)
        and result.get("aer_packages") == ["qiskit-aer-york-compat", "qiskit-aer-york-runtime"]
        and "native_pyscf" in checks
        and algorithms.issubset(checks.get("york_statevector", {}))
        and (algorithms | {"runtime_local"}).issubset(checks.get("york_aer", {}))
    )


def make_report(directory, needs, target="windows"):
    """Evaluate only the selected target, including missing jobs and missing evidence."""
    if target not in ("windows", "linux"):
        raise ValueError(f"Unknown target {target!r}")
    windows = target == "windows"
    system = "Windows" if windows else "Linux"
    label = "windows-2022" if windows else "ubuntu-24.04"
    required = ["inventory", "static-review", "modular-install", "nature-driver"]
    required += ["windows-native"] if windows else ["cpu-compatibility", "cuda-wheel"]
    checks = {name: needs.get(name, {}).get("result", "missing") for name in required}
    failures = [f"{name} ({status})" for name, status in checks.items() if status != "success"]

    def records(pattern):
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.rglob(pattern))]

    inventory_file = directory / "inventory.json"
    versions = (
        json.loads(inventory_file.read_text(encoding="utf-8")) if inventory_file.exists() else {}
    )
    packages = versions.get("packages", {})
    runtime310 = versions.get("runtime310") if not windows else None
    if (
        versions.get("target") != target
        or not packages_complete(versions, target)
        or (not windows and not runtime310)
    ):
        failures.append("Incomplete release inventory")

    smoke_results = records("smoke-*.json")
    regressions = records("windows-regressions.json") if windows else []
    algorithms = []
    defaults = records("windows-default.json") if windows else []
    default_verified = len(defaults) == 1 and windows_default_passed(defaults[0])
    preset_verified = False
    if windows:
        if len(smoke_results) != 1 or not smoke_results[0].get("python", "").startswith("3.12."):
            failures.append("Expected a Windows Python 3.12 CPU result")
        algorithms = records("windows-native.json")
        if not default_verified:
            failures.append("Missing or invalid Windows Aer-free default evidence")
        preset_verified = len(algorithms) == 1 and windows_algorithms_passed(algorithms[0])
        if not preset_verified:
            failures.append("Missing or invalid Windows x64 York algorithm evidence")
        if len(regressions) != 1 or not complete_regressions(regressions[0]):
            failures.append("Missing or invalid Windows native regression evidence")
    else:
        linux_versions = {".".join(r.get("python", "").split(".")[:2]) for r in smoke_results}
        if (
            len(smoke_results) != 6
            or len(linux_versions) != 6
            or not {"3.10", "3.11", "3.12", "3.13", "3.14"} <= linux_versions
        ):
            failures.append("Incomplete Linux Python matrix")
        if len(list(directory.rglob("gpu-wheel.json"))) != 1:
            failures.append("Missing or duplicate Linux CUDA wheel metadata")

    for result in smoke_results:
        if (
            result.get("status") != "passed"
            or result.get("device") != "CPU"
            or not result.get("tests")
            or result.get("aer_distribution", "").lower().replace("_", "-")
            != ("qiskit-aer-york-compat" if windows else "qiskit-aer-york-rev")
            or (windows and not result.get("versions", {}).get("qiskit-aer-york-runtime"))
            or result.get("platform", {}).get("system") != system
            or (
                windows
                and result.get("platform", {}).get("machine", "").lower() not in {"amd64", "x86_64"}
            )
        ):
            failures.append(f"Invalid {system} CPU result for Python {result.get('python')}")
        for name in ("qiskit", "qiskit-ibm-runtime"):
            expected = packages.get(name, {}).get("version")
            if (
                not windows
                and name == "qiskit-ibm-runtime"
                and result.get("python", "").startswith("3.10.")
            ):
                expected = runtime310
            if result.get("versions", {}).get(name) != expected:
                failures.append(f"Unexpected {name} version on Python {result.get('python')}")

    modular_results = records("modular-*.json")
    if len(modular_results) != 1 or any(
        result.get("label") != label
        or result.get("passed") is not True
        or result.get("core_dependencies") != []
        or result.get("native_aer_installed") is not False
        or result.get("nature_without_pyscf") is not True
        or result.get("array_transport") is not True
        for result in modular_results
    ):
        failures.append(f"Missing or invalid {system} modular installation evidence")
    data_results = records("data-*.json")
    if len(data_results) != 1 or any(
        result.get("platform_system") != system
        or result.get("passed") is not True
        or result.get("array_views_share_payload") is not True
        for result in data_results
    ):
        failures.append(f"Missing or invalid {system} packed array evidence")
    nature_results = records("nature-native.json")
    if len(nature_results) != 1 or any(
        result.get("passed") is not True
        or result.get("runtime") != "native"
        or result.get("controller_system") != system
        or result.get("worker_platform", {}).get("system") != system
        or (
            windows
            and result.get("worker_platform", {}).get("machine", "").lower()
            not in {"amd64", "x86_64"}
        )
        or result.get("native_aer_installed") is not False
        or result.get("array_transport") is not True
        or result.get("binary_matches_fcidump") is not True
        or result.get("rohf_spin_verified") is not True
        for result in nature_results
    ):
        failures.append(f"Missing or invalid native {system} PySCF evidence")
    passed = not failures
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "target": target,
                "failures": failures,
                "algorithm_versions": [result.get("versions") for result in algorithms],
                "default_versions": [result.get("versions") for result in defaults],
                "regressions": regressions,
                "packages": packages,
                "runtime310": runtime310,
                "checks": checks,
                "modular": modular_results,
                "nature": nature_results,
                "data": [
                    {
                        k: v
                        for k, v in result.items()
                        if k not in ("median_seconds", "python_tracked_peak_bytes")
                    }
                    for result in data_results
                ],
                "passed": passed,
                "source_commit": os.environ.get("GITHUB_SHA", "local"),
                "smoke": [
                    {
                        key: result.get(key)
                        for key in (
                            "python",
                            "platform",
                            "device",
                            "status",
                            "versions",
                            "tests",
                            "error",
                        )
                    }
                    for result in smoke_results
                ],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    heading = (
        f"PASS - {system} CPU, modular installation, native PySCF and "
        + ("Windows algorithm workflows" if windows else "CUDA packaging")
        if passed
        else "FAIL - review required"
    )
    lines = [
        f"# York {system} compatibility review",
        "",
        heading,
        "",
        f"Tested source commit: `{os.environ.get('GITHUB_SHA', 'local')}`.",
        "",
        "**GPU execution: NOT TESTED by hosted CI.**",
        "Results apply only to the selected platform and the tested configurations.",
        "",
        "## Latest stable release inventory",
        "",
        "| Distribution | Exact stable version | Requires Python |",
        "| --- | --- | --- |",
    ]
    for name, entry in packages.items():
        lines.append(
            f"| {name} | {entry['version']} | {entry.get('requires_python') or 'unspecified'} |"
        )
    if not windows:
        lines += [
            "",
            f"Python 3.10 compatibility target: IBM Runtime {runtime310 or 'unknown'} "
            "(latest stable admitting 3.10 by Requires-Python). "
            "Python 3.11+ checks use the global stable version above.",
        ]
    if versions.get("upstream_gpu_version_matches_cpu") is False:
        lines += [
            "",
            "Upstream CPU and GPU PyPI versions differ; this is inventory information, not a York CI failure.",
        ]
    lines += ["", "## Job outcomes", "", "| Job | Outcome |", "| --- | --- |"]
    lines += [f"| {name} | {result} |" for name, result in checks.items()]
    if failures:
        lines += ["", "## Failed requirements", ""] + [f"- {reason}" for reason in failures]
    if default_verified:
        lines += [
            "",
            "Windows default passed Bell, Grover, VQE, QAOA, density-matrix damping, Pauli expectation and measurement feedback without an Aer or native runtime wheel.",
        ]
    if preset_verified:
        preset = algorithms[0]["versions"]
        lines += [
            "",
            "## Windows x64 algorithm preset",
            "",
            f"York Aer and lightweight backend passed Grover, VQE, QAOA, SamplerQNN and SQD. "
            f"Native PySCF and Runtime local mode passed. "
            f"Preset Qiskit {preset.get('qiskit')}, Runtime {preset.get('qiskit-ibm-runtime')}.",
        ]
    lines += ["", "## Installed-wheel functional evidence", ""]
    if len(regressions) == 1 and complete_regressions(regressions[0]):
        lines.append(
            f"- Windows native regressions: {regressions[0]['tests_run']} passed, 0 skipped."
        )
    for result in smoke_results:
        lines.append(
            f"- {result.get('platform', {}).get('system', 'unknown OS')} "
            f"Python {result.get('python', 'unknown')}: {result.get('status', 'unknown')}; "
            f"{len(result.get('tests', []))} completed checks; device {result.get('device', 'unknown')}; "
            f"IBM Runtime {result.get('versions', {}).get('qiskit-ibm-runtime', 'unknown')}."
        )
        if result.get("error"):
            lines.append(f"  Failure: {result['error']}")
    lines += ["", "## Lightweight install evidence", ""]
    for result in modular_results:
        lines.append(
            f"- {result.get('label')}: core has zero runtime dependencies; CPU and Nature run without native Aer/PySCF; passed={result.get('passed')}."
        )
    for result in nature_results:
        lines.append(
            f"- {result.get('controller_system')} native PySCF {result.get('pyscf_version')} H2 calculation and York CPU execution: passed={result.get('passed')}; energy error={result.get('error')}."
        )
    for result in data_results:
        lines.append(
            f"- {result.get('platform_system')} packed array transport: "
            f"passed={result.get('passed')}; shared views={result.get('array_views_share_payload')}; "
            f"synthetic payload ratio={result.get('payload_ratio')}."
        )
    if not smoke_results:
        lines.append("No functional evidence was produced; inspect failed or skipped jobs.")
    lines += [
        "",
        "Static review means syntax/undefined-name checks, formatting of York tooling,",
        "and unit tests for the CI tools. It is not an AI review or a human approval.",
        "No changes are automatically committed, merged, released, or sent upstream.",
    ]
    return {
        "target": target,
        "passed": passed,
        "fingerprint": fingerprint,
        "body": "\n".join(lines) + "\n",
    }


def packages_complete(versions, target):
    """A missing inventory must not turn a partial report into a pass."""
    names = LINUX_PACKAGES if target == "linux" else PACKAGES
    return all(versions.get("packages", {}).get(name, {}).get("version") for name in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    inventory_parser = subcommands.add_parser("inventory")
    inventory_parser.add_argument("--output", type=Path, required=True)
    inventory_parser.add_argument("--target", choices=("windows", "linux"), default="windows")
    wheel_parser = subcommands.add_parser("check-wheel")
    wheel_parser.add_argument("wheel", type=Path)
    wheel_parser.add_argument("--gpu", action="store_true")
    wheel_parser.add_argument("--split", action="store_true")
    regression_parser = subcommands.add_parser("windows-regressions")
    regression_parser.add_argument("--output", type=Path, required=True)
    report_parser = subcommands.add_parser("report")
    report_parser.add_argument("--artifacts", type=Path, required=True)
    report_parser.add_argument("--target", choices=("windows", "linux"), default="windows")
    args = parser.parse_args()
    if args.command == "inventory":
        result = inventory(args.target)
        write_json(args.output, result)
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a", encoding="utf-8") as stream:
                stream.write(f"qiskit={result['packages']['qiskit']['version']}\n")
                stream.write(f"runtime={result['packages']['qiskit-ibm-runtime']['version']}\n")
                if args.target == "linux":
                    stream.write(f"runtime310={result['runtime310']}\n")
        print(json.dumps(result, indent=2))
    elif args.command == "check-wheel":
        print(json.dumps(check_wheel(args.wheel, args.gpu, args.split), indent=2))
    elif args.command == "windows-regressions":
        windows_regressions(args.output)
    else:
        result = make_report(
            args.artifacts, json.loads(os.environ.get("NEEDS_JSON", "{}")), args.target
        )
        write_json(args.artifacts / "review.json", result)
        (args.artifacts / "review.md").write_text(result["body"], encoding="utf-8")
        # Redirected Windows consoles can use a legacy code page even with -I.
        # Keep Unicode diagnostics in the artifacts and escape only for stdout.
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="backslashreplace")
        print(result["body"])
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as stream:
                stream.write(result["body"])


if __name__ == "__main__":
    main()
