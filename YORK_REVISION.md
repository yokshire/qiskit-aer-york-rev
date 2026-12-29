# York revision maintenance and automation

This is an unofficial independent **general-purpose** customization of Qiskit Aer.
The default modular core has zero runtime dependencies; CPU engines, circuit
framework integrations and GPU runtimes are explicitly selected plugins. The original
source history, Apache-2.0 license, and contributor notices are retained.
It does not replace or close upstream PRs #2458 and #2459 in
`Qiskit/qiskit-aer`; their existing branches and AI disclosure are unchanged.

## Source and distribution identity

- Bootstrap source: upstream commit `755381a015037c66af3e3d0cc54ff1a56dbe7ace`.
- Integrated patches: the CUDA/C++ compiler-selection fix and local-wheel
  `$ORIGIN` RPATH fix, including both verification tools and release notes.
- York module train: **0.4.0** (plugin API 1). The default Windows preset
  installs `qiskit-aer-york-core`, the Qiskit integration and CPU statevector.
- Native implementation: `qiskit-aer-york-runtime` 0.17.2.post2.dev3. Its
  historical version identifies the bundled Aer implementation, not York's
  plugin API or the version of the Qiskit SDK.
- Optional legacy import layer: `qiskit-aer-york-compat` 0.4.0. It requires
  the exact native build, and owns `qiskit_aer` instead of the runtime.
- GPU plugin wheels: 0.4.0; depend on the core and optional Qiskit integration,
  not the full native bundle. See [modular architecture](MODULAR_ARCHITECTURE.md).
- Optional plugins: `qiskit-aer-york-opencl` and `qiskit-aer-york-cupy`, using
  separate `qiskit_aer_york_*` namespaces. They run independently of the native CPU bundle and can coexist with it.
- Older standalone CUDA 12 name: `qiskit-aer-york-rev-gpu`.
- The earlier standalone CPU (`qiskit-aer-york-rev`) and GPU wheels, the
  optional facade and upstream Aer each own `qiskit_aer`. Never mix them.
- There is no published York wheel yet. CI builds are not release artifacts;
  the CUDA CI build targets compute capability 8.6, not all NVIDIA GPUs.

The upstream patch disclosure is retained verbatim for provenance:

AI tool used: OpenAI Codex (model: `gpt-daybreak-blue-latest` for the initial implementation; GPT-6 for follow-up review and verification tooling).

York automation was also prepared with OpenAI Codex. Its automated review is
deterministic testing/reporting, **not** an AI code review.

### Package version policy

York controls its own version line. During 0.x, patch updates retain the
declared API and compatible first-party modules require the same minor line
(`>=0.4,<0.5`). Change the train for incompatible packaging changes. Increment
the integer plugin API only for a breaking factory/protocol change. Retain
the legacy entry points when migrating clients. The Windows preset deliberately
uses an **exact** tested set, not every combination allowed by those ranges.

For a new set, update the package project metadata, native VERSION.txt and
runtime pins when applicable, and the expectations in `tools/york_windows.py`.
Build from a clean checkout, validate the complete 11-wheel manifest, and
test a fresh environment. Do not mix artifacts from different commits. A
manifest records filenames, versions and SHA-256 hashes, not authenticity.
CI artifacts are for testing, not a PyPI release or a signing service.

## Schedule and scope

`York Compatibility and Review` runs on:

- Every **3 hours**, at **00:00, 03:00, 06:00, 09:00, 12:00, 15:00, 18:00,
  and 21:00 Asia/Seoul**. The UTC schedule uses the same three-hour boundaries.
- Pushes to `main` and pull requests targeting `main`.
- Manual **Run workflow** requests.

GitHub schedules can be delayed/dropped under load and public-repository
schedules can be disabled after 60 days without repository activity. This is
not a hard real-time scheduler. No local Codex task is required.

**Windows x64 is the supported native execution target.** All PR, main push and scheduled checks
run on Windows Server 2022 with CPython 3.12. No WSL, Bash, or separate OS runner
is required for a Windows result. A missed or cancelled required job, missing
evidence or a failed test causes the report to fail.

1. Resolve current non-yanked stable Qiskit and IBM Runtime releases from PyPI.
   The native wheel smoke test installs and checks those exact versions. The
   report also lists upstream Aer as a version reference.
2. Build York from source with MSVC and vcpkg. Check CPU wheel metadata,
   dependencies, Bell sampling across simulation methods, exact statevector,
   density matrix, unitary and superoperator results, amplitude damping, Aer
   primitives and IBM Runtime local primitives. Run the accelerator contracts
   and native bridge checks. No IBM API credentials or paid QPU calls are used.
   The installed Windows wheel must also pass the native regression suite in
   `test/york`. Its report checks coverage per module and rejects skipped
   cases. CVXPY is installed for the noise approximation test only, not as a
   required dependency of the distributed simulator.
3. Test the split controller before installing the legacy aliases. Verify a
   separate default install without either wheel, then install the complete
   Windows backend in another environment with the pinned
   [Windows preset](WINDOWS_NATIVE.md). Require the current commit's Grover,
   VQE, QAOA, SamplerQNN and SQD results on both the York and lightweight
   backends, plus the native PySCF and Runtime local checks.
4. Build nine independent wheels and verify the dependency-free core,
   lightweight CPU execution, Nature without PySCF, and shared packed arrays.
   A separate environment tests native Windows PySCF with RHF and ROHF and
   compares the binary and FCIDump routes.
5. Check Python syntax, undefined names, formatting and offline CI regressions.
   Store JSON, Markdown and wheel artifacts for 30 days. The report lists
   failed requirements even when a build produces no results.

The trusted Windows workflow maintains one automated compatibility issue.
A changed failure updates it and a passing Windows run closes it. PRs and
manual Linux diagnostics cannot write to this issue. A stale commit cannot
override the current branch's status. The fingerprint ignores benchmark
timings and peak allocations, which remain available in the artifacts.

### Optional diagnostic outside the Windows support target

Select **Run workflow** and choose `target=linux` to check Linux x86-64
CPU wheels across Python 3.10–3.14 and the latest stable `3.x`, Linux modular
and native PySCF execution, and standalone CUDA 12 packaging. The 3.10 job
uses the latest stable Runtime admitting that interpreter by Requires-Python.
Other jobs use the global latest Runtime. The CUDA validation covers metadata,
compiler selection and six ELF RPATHs. It does not run a physical GPU.
This diagnostic reports only Linux results.

The hosted Linux CPU jobs reserve extra glibc static TLS with
`GLIBC_TUNABLES=glibc.rtld.optional_static_tls=4096` before Python starts.
Python 3.15 with Qiskit 2.6 can otherwise fail to import the installed York
extension with `libgomp.so.1: cannot allocate memory in static TLS block`.
This is an execution-environment workaround, not a change to Aer imports or
proof that a wheel works without it. If the same error occurs locally, set
the variable when launching the isolated Python process; changing it after
Python starts is too late. CUDA packaging checks do not use this workaround.

## Default CPU build

Use a clean source checkout for each build so stale `_skbuild` caches cannot
mix CPU/GPU compiler settings. `tools/york_build.py` refuses to reuse existing
build caches, virtual environments, or wheels. It creates separate
`.venv-york-build` and `.venv-york` environments: Conan 1.x's build-only
`urllib3<1.27` dependency must not be mixed with current IBM Runtime's
`urllib3>=2.4` dependency.

The helper uses system C++ libraries by default, without CUDA or Thrust:

- Linux: a C++ compiler, OpenBLAS, spdlog, and nlohmann-json development packages.
  The optional Ubuntu diagnostic uses `libopenblas-dev libspdlog-dev nlohmann-json3-dev`.
- macOS: Xcode command-line tools and Homebrew `spdlog nlohmann-json libomp`.
  Apple Accelerate provides BLAS. Local builds are outside the Windows checks.
- Windows: Visual Studio 2022 C++ build tools and vcpkg `spdlog` and
  `nlohmann-json` with the `x64-windows-static-md` triplet. Set
  `CMAKE_ARGS` to the vcpkg CMake toolchain and target triplet as in the workflow.
  The existing bundled Windows OpenBLAS library is included in the wheel.

```text
py -3.12 tools/york_build.py --split-windows --qiskit 2.6.3 --runtime 0.53.0
```

The split build produces a Windows controller and a separate pure-Python import
facade. Without `--split-windows`, the helper keeps the old standalone layout.
`--use-conan` is available for existing Conan 1.x build setups instead of system
libraries. The helper does not install system packages or compilers. This is
a development wheel for the build platform, not a portable release wheel.
Existing Aer APIs/imports and simulation methods are retained. IBM Runtime is
installed for verification only; the package itself does not require it.

## Maintenance

GitHub Actions checks compatibility; it does not repair or merge code. Keep
changes on York branches, preserve the Aer API, licenses, attribution, and AI
disclosure, and include an installed-wheel regression for each fix. The native
Windows checks do not depend on a local scheduler, WSL, or a cloud QPU.

## Optional GPU execution boundary

The new [accelerator plugins](accelerators/README.md) add native Windows GPU
execution to the CPU base and a common vendor-neutral OpenCL path. CUDA and
ROCm/HIP have separate entry points. CUDA requires a CUDA CuPy build, ROCm
requires a HIP CuPy build, and Intel uses OpenCL. API 1 keeps the original
statevector contract. The York 0.4 providers also implement density matrices,
noise, dynamic circuits and on-device sampling and expectation values.
Hosted CI builds both plugin wheels and runs contract tests against the built
CPU package on Windows x64. Those tests do not exercise physical GPUs.

The remaining instructions below describe the **older standalone native CUDA
build**, which has broader Aer GPU features but shares the base import namespace.

**Hosted CI does not execute on a physical GPU.** Successful compilation,
dependency resolution, and ELF metadata do not prove GPU availability, driver
compatibility, sampling execution, or portability to other GPU architectures.

Use a separately provisioned environment with an NVIDIA GPU and driver to run
the strict GPU smoke check. It fails if GPU is unavailable or Aer's simulator
result metadata reports a different device. Do not install a permanent public
PR-accessible self-hosted runner on a personal machine as part of this setup.

After installing a York GPU wheel and the exact Qiskit/Runtime versions into a
fresh virtual environment, install the smoke tool's `packaging` dependency
(this is not an Aer runtime requirement) and run **outside the source tree**:

```bash
/path/to/venv/bin/python -m pip install 'packaging>=24,<27'
env -u LD_LIBRARY_PATH /path/to/venv/bin/python -I \
  /path/to/source/tools/york_smoke.py --device GPU --output /tmp/york-gpu-smoke.json
```

For a local CUDA build, provide the same system development libraries as the
workflow (`libopenblas-dev`, `libspdlog-dev`, and `nlohmann-json3-dev`), an
appropriate compiler, and a CUDA 12 toolkit. The optional GPU build remains
Linux-specific and uses the existing Bash helper:

```bash
CUDACXX=/path/to/cuda/bin/nvcc bash tools/york_build.sh gpu <exact-qiskit-version> <exact-runtime-version> local
```

Upstream deployment workflows are archived in
`contrib/upstream-workflows/` and are not automatically executed in this repo.
PyPI publishing, releases, broader CUDA/Python/OS support, and permanent GPU CI
require separate validation and configuration.
