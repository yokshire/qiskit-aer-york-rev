# Native Windows setup

The supported native target is Windows x64, CPython 3.12. No WSL, Bash, Linux
interpreter, IBM credentials or compiler is required for the default install.
Use PowerShell in the checkout root or the root of the extracted Windows kit.
A new venv is required; the installer will not overwrite an existing environment.

```powershell
py -3.12 -I tools/york_windows.py install
```

This installs Qiskit 2.6.3, Algorithms 0.4.0, York core, Qiskit integration and
the York statevector engine. No official Aer, native controller or GPU SDK.
It runs `pip check`, confirms import ownership, then checks Bell, Grover, VQE
and QAOA. Evidence goes to `artifacts/windows-native.json` unless you select a
different `--output`. Choose `.venv-windows\Scripts\python.exe` in your IDE.
Keep notebooks outside the source tree because it contains the original
`qiskit_aer` sources. The commands below use `-I` to prevent shadowing.

```python
from qiskit import QuantumCircuit, transpile
from qiskit_aer_york import Simulator, Toolkit

backend = Simulator().backend
circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)
circuit.measure_all()
print(backend.run(transpile(circuit, backend), shots=1024).result().get_counts())
print(Toolkit().describe("statevector").capabilities)
```

Use the SDK's BackendSamplerV2 and BackendEstimatorV2 on this backend. The
default install also supports mixed states, noise and classical feedback.
For example, use the following after the imports above:

```python
from qiskit_aer_york_qiskit import save_density_matrix, save_expectation_value
from qiskit_aer_york_qiskit.noise import NoiseModel, amplitude_damping_error

noise = NoiseModel()
noise.add_quantum_error(amplitude_damping_error(0.25), "x", [0])
q = QuantumCircuit(2, 2)
q.x(0)
save_expectation_value(q, "Z", [0])
q.measure(0, 0)
with q.if_test((q.clbits[0], True)):
    q.x(1)
q.measure(1, 1)
result = Simulator("density_matrix").run(q, noise_model=noise, shots=1024, seed_simulator=91).result()
print(result.data()["expectation_value"], result.get_counts())  # -0.5 and only 00/11
```

Replace the simulator with `Simulator("cuda", method="density_matrix")` for
NVIDIA. This is **not** a Windows CUDA build of the C++ controller.

## Choose a runtime

| Install option | What the venv contains in addition to the default | Rerun with `check --aer` |
|---|---|---|
| None (or `--light`) | Nothing else | `light` |
| `--native` | York C++ runtime and `Simulator("native-aer")`, no `qiskit_aer` import | `native` |
| `--compat` | The above plus a separate legacy `qiskit_aer` facade | `york` |
| `--upstream` | Official Aer 0.18.4 for comparison, no York C++ engine | `upstream` |

The Windows kit contains `tools/york_windows.py` and `wheels/york-manifest.json`
next to the 11 York wheels. The installer automatically selects that set.
For a checkout and a trusted extracted `york-windows-native` CI artifact, pass
`--wheel-dir <path-to-extracted-wheels>`. It checks names, package versions,
namespaces and SHA-256 values before creating a venv. This detects stale or
mixed files, **not** a malicious replacement of the entire kit. Use only a
trusted build. Third-party dependencies still download from the configured
Python index; this is not an offline installer.

```powershell
# Run these from the extracted kit, or add --wheel-dir in a source checkout.
py -3.12 -I tools/york_windows.py install --native --venv artifacts/native --output artifacts/native.json
py -3.12 -I tools/york_windows.py install --compat --venv artifacts/compat --features algorithms ml chemistry runtime sqd --output artifacts/compat.json
.\artifacts\compat\Scripts\python.exe -I -c "from qiskit_aer import AerSimulator; print(AerSimulator().available_methods())"
```

To build from source see [native prerequisites](YORK_REVISION.md). With
the resulting `qiskit_aer_york_runtime-*-cp312-cp312-win_amd64.whl`, pass
`--york-wheel <path>` instead of `--wheel-dir` to build the Python plugins
from this checkout. Add `--compat` for older scripts. The earlier single
`qiskit_aer_york_rev-0.17.2.post2.dev0-...` wheel still works by itself with
`--york-wheel` and already provides the old import path. Never combine that
wheel, the facade or upstream Aer. Use separate environments for comparisons:
the full engines also register Qiskit circuit methods and C++ types.

## Select only the required features

An explicit feature list replaces the default (`algorithms`). For example:

```powershell
py -3.12 -I tools/york_windows.py install --venv artifacts/science --features algorithms ml chemistry sqd --output artifacts/science.json
py -3.12 -I tools/york_windows.py install --venv artifacts/nvidia --features algorithms chemistry cuda12 --output artifacts/nvidia.json
py -3.12 -I tools/york_windows.py install --venv artifacts/intel --features algorithms opencl --output artifacts/opencl.json
.\artifacts\science\Scripts\python.exe -I tools/york_windows.py check --aer light --features algorithms ml chemistry sqd --output artifacts/science-recheck.json
```

GPU presets run a single-precision Bell circuit and require GPU device metadata.
OpenCL uses the first available GPU. Select an Intel GPU explicitly in your code
with `Simulator("opencl", precision="single", engine_options={"vendor": "intel"})`.
Use `Simulator("cuda")` for NVIDIA. Gate evolution, inverse-CDF sampling and
Pauli sums run on-device. Seeded uniforms, readout errors, classical control
and histogram formatting run on the host. The installer does not install drivers.
See [hardware checks and limitations](accelerators/README.md).

### Independent engine checks

Run the packaged probe with the interpreter of your chosen environment:

```powershell
.\.venv-windows\Scripts\python.exe -I tools/york_research_smoke.py --output artifacts/cpu.json
.\artifacts\nvidia\Scripts\python.exe -I tools/york_research_smoke.py --engine cuda --vendor nvidia --output artifacts/gpu.json
.\artifacts\intel\Scripts\python.exe -I tools/york_research_smoke.py --engine opencl --vendor intel --precision single --output artifacts/igpu.json
```

For an environment with `--compat` and a GPU feature, pass `--legacy` on
the corresponding GPU command. The probe checks the reported device,
numerics against Qiskit, nonconsecutive qubits, mixed-state sampling, 129
Pauli terms, dynamic feedback and reproducibility across 65,536-shot chunks.

| Option | Package and tested use | Scope |
|---|---|---|
| algorithms | qiskit-algorithms 0.4.0, Grover on a marked state, VQE on Z, QAOA on ZZ | Ecosystem Member |
| ml | qiskit-machine-learning 0.9.1, SamplerQNN forward pass | Ecosystem Member |
| chemistry | qiskit-nature 0.8.0, native PySCF 2.15.1, H₂ reference and mapped Hamiltonian comparison | Ecosystem Member, external chemistry driver |
| runtime | qiskit-ibm-runtime 0.53.0, local SamplerV2 with Aer | Requires --compat, a legacy York wheel or --upstream |
| sqd | qiskit-sqd 1.0.0, fermion subspace diagonalization with sampled determinants | Experimental project, pulls PySCF and JAX |
| cuda12 | CuPy CUDA 12.x 14.3.0 with toolkit components | NVIDIA GPU and compatible driver |
| opencl | PyOpenCL 2026.1.5 | GPU with a vendor OpenCL runtime |
| optimization | qiskit-optimization 0.7.0, local binary objective via NumPyMinimumEigensolver | Alumni, optional legacy check |
| finance | qiskit-finance 0.4.1, two synthetic assets via Optimization | Deprecated Alumni, optional legacy check |

[IBM's support tiers](https://quantum.cloud.ibm.com/docs/en/qiskit/install-qiskit)
apply to the SDK. [Ecosystem classifications](https://qiskit.github.io/ecosystem/classifications/)
describe project status. Neither certifies every algorithm on Windows or endorses
York. These checks exercise small public-API examples. The legacy options allow
source distributions for docplex and fastdtw; all other third-party requirements
use wheels. The default preset does not install these legacy packages.

## Updating safely

Keep the working environment until the new one passes. Extract a single trusted
build to a fresh directory, choose a new `--venv`, repeat your feature list and
switch the interpreter only after `check` passes. To roll back, select the
previous interpreter. Do not upgrade one member of a checked set in place.

Windows CI verifies the current stable SDK and IBM Runtime in a separate native
smoke environment as well as the pinned preset. Runtime checks are local only.
Hosted Windows CI does not certify a physical GPU.

## Numerical behavior

Use native build `0.17.2.post2.dev2` or later for typed classical expressions.
The earlier standalone and first split build could wrap high register bits
in `expr.equal` and invert `Uint` to `Bool`. Expressions use 1–64-bit unsigned
integers; wider operands are rejected. Tuple conditions such as
`circuit.if_test((register, mask))` use a different path and can be wider.
The migration option preserves the old binary, not fixes made after it was built.

The lightweight and accelerator adapters execute supported custom unitary
gates by their matrices, even if their names coincide with directives. The
native controller expects decomposed instructions. For a named composite
created with `to_gate()` or `to_instruction()`, decompose it into supported
operations before native execution. Do not use `counts` or `memory` as save
labels when the same field would be generated by the backend. Native Aer
can generate counts whenever classical bits are allocated, even without a
measurement. Passing `memory=True` requests per-shot data; a run option
overrides the backend default for that run only.

York's two Python statevector adapters validate single-precision gates with
absolute and relative tolerances of four float32 epsilons. Double precision
retains 1e-10. This accepts a rounded complex64 Hadamard while still rejecting
nonfinite values and materially nonunitary inputs. The norm guard remains enabled.
Terminal sampling reuses one cumulative distribution and draws at most 65,536
indices at a time. Counts-only jobs aggregate repeated samples before converting
them to classical bit strings. Per-shot memory remains available with memory=True.
This bounds sampling scratch space, but saved results and the number of distinct
outcomes can still grow. The [modular architecture](MODULAR_ARCHITECTURE.md)
describes separate installation paths and device-specific limits.
