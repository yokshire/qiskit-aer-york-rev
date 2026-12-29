# Native Windows setup

This preset targets x64 CPython 3.12 on Windows 10 or newer. It uses Windows
Python, pip, and native wheels. No WSL, Bash, Linux interpreter, compiler, or
IBM credentials are needed for the default path. Run from this checkout in
PowerShell. A new virtual environment is required for each installation.

```powershell
py -3.12 -I tools/york_windows.py install
```

The default installs Qiskit 2.6.3, official Aer 0.18.4, Algorithms 0.4.0 and
York's optional statevector engine into `.venv-windows`. It checks dependencies,
runs Bell, Grover, VQE and QAOA on both backends and writes
`artifacts/windows-native.json`. Existing global packages are untouched.

Select the environment's Scripts/python.exe in your IDE. Put notebooks and
scripts outside this source root so the local qiskit_aer source directory does
not shadow the installed package. For example, use the following from the checkout.

```powershell
$python = (Resolve-Path .\.venv-windows\Scripts\python.exe).Path
Set-Location $env:TEMP
& $python -c "from qiskit_aer import AerSimulator; print(AerSimulator().available_methods())"
```

Existing code retains its imports and result types.

```python
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

backend = AerSimulator()
circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)
circuit.measure_all()
print(backend.run(transpile(circuit, backend), shots=1024).result().get_counts())
```

For the lightweight path change the backend construction to
`from qiskit_aer_york import Simulator` and `backend = Simulator().backend`.
Use the same Qiskit transpiler, BackendSamplerV2 and BackendEstimatorV2.
The lightweight engine supports ideal statevector evolution, up to four target
qubits per gate and terminal measurement. Use Aer for noise and dynamic circuits.
Installing official Aer alongside York's lightweight packages leaves the official
Aer implementation intact. York's sampling changes apply to its own lightweight
and accelerator adapters. They do not modify the official Aer binary.

## Select only the required features

Run installation commands from the checkout. An explicit feature list replaces
the default list. These examples create separate environments.

```powershell
py -3.12 -I tools/york_windows.py install --light --venv artifacts/light --features algorithms
py -3.12 -I tools/york_windows.py install --venv artifacts/science --features algorithms ml chemistry runtime sqd
py -3.12 -I tools/york_windows.py install --venv artifacts/legacy --features optimization finance
```

Use `--output` for separate JSON evidence. To rerun checks on an installed
environment, use its interpreter and select the matching Aer owner.

```powershell
.\artifacts\science\Scripts\python.exe -I tools/york_windows.py check --aer upstream --features algorithms ml chemistry runtime sqd
```

| Option | Package and tested use | Scope |
|---|---|---|
| algorithms | qiskit-algorithms 0.4.0, Grover on a marked state, VQE on Z, QAOA on ZZ | Ecosystem Member |
| ml | qiskit-machine-learning 0.9.1, SamplerQNN forward pass | Ecosystem Member |
| chemistry | qiskit-nature 0.8.0, native PySCF 2.15.1, H₂ reference and mapped Hamiltonian comparison | Ecosystem Member, external chemistry driver |
| runtime | qiskit-ibm-runtime 0.53.0, local SamplerV2 with Aer | Requires full Aer for this local execution path |
| sqd | qiskit-sqd 1.0.0, fermion subspace diagonalization with sampled determinants | Experimental project, pulls PySCF and JAX |
| optimization | qiskit-optimization 0.7.0, local binary objective via NumPyMinimumEigensolver | Alumni, optional legacy check |
| finance | qiskit-finance 0.4.1, two synthetic assets via Optimization | Deprecated Alumni, optional legacy check |

[IBM's support tiers](https://quantum.cloud.ibm.com/docs/en/qiskit/install-qiskit)
apply to the SDK. [Ecosystem classifications](https://qiskit.github.io/ecosystem/classifications/)
describe project status. Neither certifies every algorithm on Windows or endorses
York. These checks exercise small public-API examples. The legacy options allow
source distributions for docplex and fastdtw; all other third-party requirements
use wheels. The default preset does not install these legacy packages.

## Full York build

Use a dedicated environment with the Windows x64 York CPU wheel from a trusted
build of this checkout. It shares the qiskit_aer namespace with official Aer.
The installer never places both distributions in the same environment.

```powershell
$wheel = (Get-Item .\artifacts\wheels\qiskit_aer_york_rev-*-cp312-cp312-win_amd64.whl).FullName
py -3.12 -I tools/york_windows.py install --venv artifacts/native --york-wheel $wheel --features algorithms ml chemistry runtime sqd
```

Use `check --aer york` for this mode and `check --aer light` for the Aer-free mode.
Windows x64 is the default CI target for pull requests, pushes to main and the
three-hour schedule. The Windows CI job builds the native York wheel with MSVC,
then runs this separate installation and uploads the wheel and the JSON results.
The report checks the source commit and requires both York engines to complete
the algorithm examples. The latest SDK/Runtime smoke checks run separately from
the pinned preset. The manual Linux diagnostic has its own report and cannot
change the Windows compatibility issue. Building the
wheel locally requires the [native build prerequisites](YORK_REVISION.md).
IBM Runtime local simulation uses Aer internally. Use Qiskit SDK backend primitives
for direct lightweight execution. No cloud hardware is accessed by these tests.

## Numerical behavior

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
