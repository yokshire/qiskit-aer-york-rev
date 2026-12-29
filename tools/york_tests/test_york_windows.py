# Licensed under the Apache License, Version 2.0.
"""Offline tests for Windows installation selection and bundle validation."""

import argparse
import json
from pathlib import Path
import runpy
import tempfile
import tomllib
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
WIN = runpy.run_path(str(ROOT / "tools/york_windows.py"))
PREFIX = WIN["PREFIX"]


def plan(**options):
    defaults = dict(
        upstream=False,
        native=False,
        compat=False,
        york_wheel=None,
        wheel_dir=None,
        features=["algorithms"],
    )
    return WIN["plan"](argparse.Namespace(**{**defaults, **options}))


class WindowsPresetTests(unittest.TestCase):
    def test_default_never_installs_aer(self):
        self.assertEqual(
            plan(),
            (
                "light",
                [
                    "qiskit==2.6.3",
                    "qiskit-algorithms==0.4.0",
                    "./core",
                    "./integrations/qiskit",
                    "./engines/statevector",
                ],
            ),
        )
        mode, packages = plan(upstream=True)
        self.assertEqual(mode, "upstream")
        self.assertIn("qiskit-aer==0.18.4", packages)
        self.assertNotIn("./compat", packages)
        with self.assertRaisesRegex(ValueError, "IBM Runtime"):
            plan(features=["runtime"])
        with self.assertRaisesRegex(ValueError, "Native mode"):
            plan(compat=True)

    def test_science_preset_has_only_requested_plugins(self):
        mode, packages = plan(features=["chemistry", "opencl"])
        self.assertEqual(mode, "light")
        self.assertIn("./drivers/pyscf", packages)
        self.assertIn("./accelerators/opencl", packages)
        self.assertNotIn("./accelerators/cupy", packages)
        self.assertNotIn("./engines/native", packages)

    def test_matching_distributions_and_train(self):
        for key, path in WIN["PROJECTS"].items():
            project = tomllib.loads((ROOT / path / "pyproject.toml").read_text(encoding="utf-8"))[
                "project"
            ]
            self.assertEqual(project["name"], PREFIX + key)
            self.assertEqual(project["version"], WIN["YORK_VERSION"])
            for dep in project["dependencies"]:
                if dep.startswith(PREFIX + "runtime"):
                    self.assertEqual(dep, WIN["RUNTIME"] + "==" + WIN["NATIVE_VERSION"])
                elif dep.startswith(PREFIX):
                    self.assertTrue(dep.endswith(">=0.3,<0.4"), dep)
                else:
                    self.assertFalse(dep.startswith("qiskit-aer"), dep)
        self.assertEqual(
            (ROOT / "qiskit_aer/VERSION.txt").read_text().strip(), WIN["NATIVE_VERSION"]
        )

    def test_mixed_and_wrong_owners(self):
        for mode, names in [
            ("light", ["qiskit-aer"]),
            ("native", [WIN["LEGACY"]]),
            ("york", [WIN["COMPAT"], WIN["RUNTIME"], "qiskit-aer"]),
            ("upstream", [WIN["RUNTIME"]]),
        ]:
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "Unexpected Aer"):
                WIN["check_layout"](mode, dict.fromkeys(names, "0.1.0"))

    def test_bundle_installs_only_selected_modules_and_detects_stale_files(self):
        # Small archive fixtures test only selection and file-integrity handling;
        # the workflow builds and executes the actual MSVC extension separately.
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for key in (*WIN["PROJECTS"], "runtime"):
                name = PREFIX + key
                native = key == "runtime"
                version = WIN["NATIVE_VERSION"] if native else WIN["YORK_VERSION"]
                stem = f"{name.replace('-', '_')}-{version}"
                namespace = {"core": "qiskit_aer_york", "compat": "qiskit_aer"}.get(
                    key, name.replace("-", "_")
                )
                tag = "cp312-cp312-win_amd64" if native else "py3-none-any"
                with zipfile.ZipFile(folder / f"{stem}-{tag}.whl", "w") as archive:
                    archive.writestr(
                        f"{stem}.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n"
                    )
                    archive.writestr(f"{namespace}/__init__.py", "")
                    if native:
                        archive.writestr(
                            f"{namespace}/backends/controller_wrappers.cp312-win_amd64.pyd", ""
                        )
            WIN["manifest"](folder)
            for options, mode, expected in [
                ({}, "light", set()),
                ({"native": True}, "native", {"native", "runtime"}),
                ({"compat": True}, "york", {"native", "runtime", "compat"}),
            ]:
                actual, packages = plan(wheel_dir=folder, **options)
                self.assertEqual(actual, mode)
                keys = {
                    Path(path).name.split("-")[0].removeprefix("qiskit_aer_york_")
                    for path in packages
                    if path.endswith(".whl")
                }
                self.assertEqual(keys, expected | {"core", "qiskit", "statevector"})
            path = folder / "york-manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["wheels"][WIN["RUNTIME"]]["sha256"] = "0" * 64
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                plan(wheel_dir=folder, native=True)

    def test_renamed_legacy_or_wrong_namespace_cannot_pass_for_a_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            name = WIN["RUNTIME"]
            version = WIN["NATIVE_VERSION"]
            stem = f"qiskit_aer_york_runtime-{version}"
            wheel = Path(temp, f"{stem}-cp312-cp312-win_amd64.whl")
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr(
                    f"{stem}.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n"
                )
                archive.writestr("qiskit_aer/__init__.py", "")
            with self.assertRaisesRegex(ValueError, "namespace"):
                plan(york_wheel=wheel)

    def test_incomplete_bundle_rejected_before_install(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "york-manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                plan(wheel_dir=folder)
