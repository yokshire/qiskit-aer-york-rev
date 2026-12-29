# Qiskit Nature and PySCF compatibility

PySCF now publishes an [official Windows x64 wheel](https://pypi.org/project/pyscf/2.15.1/#files).
Nature's data/mapping layer and the external chemistry SDK have different
platform requirements. York separates them into two optional wheels:

| Package | Purpose | PySCF dependency |
| --- | --- | --- |
| `qiskit-aer-york-nature` / `integrations/nature` | Read FCIDump, build Nature problems, map to qubits | None |
| `qiskit-aer-york-pyscf` / `drivers/pyscf` | Dispatch an explicitly selected chemistry worker | None by default; optional native extra |

The core and CPU/GPU engines require neither package. Installing the driver on
Windows does not compile/import PySCF by default. The `native` extra opts into
PySCF on Windows x64 (2.15.1 or newer), Linux, or macOS.
No runtime fallback, automatic install, WSL setup or substitute molecule occurs.
Psi4 and Gaussian are not installed or implicitly selected.

## Portable input without a chemistry runtime

No York packages are published yet. Install these local projects together:

```text
python -m pip install ./core ./data ./integrations/qiskit ./integrations/nature ./engines/statevector
```

```python
from qiskit_aer_york import load_plugin

nature = load_plugin("nature", "integration")
problem = nature.from_fcidump("molecule.fcidump")
operator = nature.qubit_operator(problem)  # Jordan-Wigner by default.
```

FCIDump contains molecular integrals, not a cached quantum simulation result.
Generate it in a supported chemistry environment beforehand, then read it on
native Windows, Linux or macOS without PySCF or WSL. Nature uses its official
[FCIDump translator](https://github.com/qiskit-community/qiskit-nature/blob/main/qiskit_nature/second_q/formats/fcidump_translator.py).
The operator contains electronic energy; add the problem's
`hamiltonian.nuclear_repulsion_energy` once for total energy. These files do not
preserve all driver properties such as dipole integrals or the molecule object.
The current worker supports RHF/ROHF and real molecular-orbital integrals.

## Native Windows (no WSL)

From a clean x64 Windows Python environment, install the local projects and opt
into the official PySCF wheel. Require binary dependencies so that an
unsupported environment fails rather than attempting a source build:

```text
python -m pip install --only-binary=:all: ./core ./data ./integrations/qiskit ./integrations/nature ./engines/statevector "./drivers/pyscf[native]"
```

```python
from qiskit_aer_york import Toolkit

problem = Toolkit().molecule(
    "pyscf", atom="H 0 0 0; H 0 0 0.735", basis="sto3g", runtime="native"
)
```

The worker is a Windows Python subprocess and defaults to the current Python.
Pass `python=r"C:\path\to\python.exe"` to use a separate native environment.
The driver does not bundle DLLs or switch to WSL if the native worker fails.
Windows ARM64 and 32-bit Python are not covered by this path. Linux and macOS
can also use the `native` extra where compatible wheels are published.

## Separate opt-in WSL mode

Install `./core ./drivers/pyscf` together into the Windows environment. Separately
prepare a Python environment inside an existing WSL distribution with PySCF
installed, following its official installation instructions. Then select it:

```python
problem = nature.from_driver(
    "pyscf", atom="H 0 0 0; H 0 0 0.735", basis="sto3g",
    runtime="wsl", python="/home/your-user/venvs/chemistry/bin/python",
    distribution="Ubuntu", threads=1, timeout=300,
)
```

Only classical PySCF calculation runs in WSL. Geometry/options travel as JSON
stdin to `wsl.exe --exec` without shell interpolation; FCIDump/reference energy
can return as JSON for legacy callers. Nature now prefers packed binary arrays
and constructs its problem directly without temporary integral files. Nature,
mapping and simulation continue in Windows. See [data transport and reuse](DATA_FLOW.md).
The worker needs PySCF but no York/Qiskit/Nature installation. The controller
imports no Linux binaries and needs no cross-OS shared-file path. Worker errors,
malformed responses and timeouts are reported explicitly. WSL must be usable.

On native Linux/macOS, opt into the SDK using:

```text
python -m pip install ./core './drivers/pyscf[native]'
```

Use `nature.from_driver("pyscf", atom=..., runtime="native")`. This launches
the current Python; supply `python="/absolute/path/to/python"` for a separate
chemistry environment. Native is the default and never switches to WSL.
`capabilities()` reports controller runtime support, not SDK installation in an
arbitrary external Python environment.

## Simulate locally

```python
from qiskit_nature.second_q.circuit.library import HartreeFock
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_aer_york import Simulator
from qiskit_aer_york_qiskit import save_expectation_value

mapper = JordanWignerMapper()
operator = nature.qubit_operator(problem, mapper)
circuit = HartreeFock(problem.num_spatial_orbitals, problem.num_particles, mapper).decompose()
save_expectation_value(circuit, operator)
result = Simulator("statevector").run(circuit).result()
energy = result.data()["expectation_value"]
total_energy = energy + problem.hamiltonian.nuclear_repulsion_energy
```

This evaluates the Hartree-Fock reference state, not a correlated ground state.
`nature.estimator(simulator, **options)` also provides BackendEstimatorV2, with
sampling uncertainty, for quantum algorithms. GPU engines use the same facade
after explicit installation. Select `Simulator("cuda")` for a direct GPU Pauli
reduction. This does not move PySCF itself to the GPU.

## Validation and boundaries

Portable tests use fresh Windows x64 environments without PySCF, Psi4
or native Aer. They compare actual CPU simulation against analytic one-orbital
vacuum/one-electron/two-electron energies and test lazy discovery and worker errors.

`tools/york_nature_smoke.py` performs a real H2 STO-3G worker calculation, reads
binary integrals locally, compares their Hamiltonian with FCIDump, and compares
York's direct circuit energy to both a separate exported-state reference and
PySCF's RHF energy. CUDA also requires zero full-state downloads during the
energy-only job. The probe checks ROHF spin/energy on H.
Local Windows-to-WSL testing with PySCF 2.14.0 yielded identical
`-1.116998996754004` Hartree values while PySCF was absent from Windows.
The Windows report requires the controller and the native worker to both run on
Windows. A WSL result cannot satisfy it. The optional Linux diagnostic checks its
own native worker separately.

```text
python -I tools/york_nature_smoke.py --runtime wsl --python /absolute/linux/python --distribution Ubuntu --output artifacts/nature-wsl.json
python -I tools/york_nature_smoke.py --runtime native --output artifacts/nature-native.json
```

To verify the fully native Windows workflow with a local NVIDIA GPU, also install the
optional CUDA engine (see [accelerator setup](accelerators/README.md)) and run:

```text
python -I tools/york_nature_smoke.py --runtime native --engine cuda --output artifacts/nature-native-cuda.json
```

The check requires real GPU gate evolution on the Windows controller and fails
if that device is unavailable. PySCF computes the integrals on the Windows CPU;
observable evaluation and reference comparisons also run on the CPU.

The old `test/benchmark/vqe_application.py` and Linux ASV files contain historical
Aqua/`qiskit.chemistry` benchmarks. Modular packages neither import nor install
them. They remain for upstream provenance; use the current integration above.
