# York modular simulator

Install the dependency-free core first, then add only the engines and integrations
you need. Neither plugin discovery nor constructing a `Simulator` imports an
engine, initializes a GPU, downloads software, or installs another package.
The first `run()` or `.backend` access loads exactly the selected engine.

No York package is published to PyPI yet. The commands below work from this
checkout in a fresh Python 3.10+ virtual environment. Once released, the core's
optional extras provide equivalent package presets.

## Package boundaries

| Distribution / source directory | Installed purpose | Heavy dependencies |
| --- | --- | --- |
| `qiskit-aer-york-core` / `core` | Registry, lazy dispatch, API negotiation | None; Python standard library only |
| `qiskit-aer-york-data` / `data` | Packed molecular arrays, binary transport and mapped reuse | NumPy only |
| `qiskit-aer-york-qiskit` / `integrations/qiskit` | Qiskit circuits, BackendV2, jobs, results and primitive adapters | Qiskit and NumPy; Qiskit brings SciPy |
| `qiskit-aer-york-nature` / `integrations/nature` | Portable molecular data and qubit mapping | Qiskit Nature; no PySCF/Psi4 SDK |
| `qiskit-aer-york-pyscf` / `drivers/pyscf` | Native Windows x64, Linux, or macOS chemistry worker; WSL opt-in | None by default; PySCF belongs to the selected worker |
| `qiskit-aer-york-statevector` / `engines/statevector` | CPU statevector and density-matrix engines | Qiskit integration; no native Aer |
| `qiskit-aer-york-opencl` / `accelerators/opencl` | OpenCL GPU state and readout kernels | Qiskit integration and PyOpenCL; vendor driver |
| `qiskit-aer-york-cupy` / `accelerators/cupy` | CUDA or ROCm GPU state and readout kernels | Qiskit integration; separately selected CuPy SDK build |
| `qiskit-aer-york-native` / `engines/native` | Bridge for `Simulator("native-aer")` | Requires an explicitly selected York runtime to execute; never selects upstream Aer |
| `qiskit-aer-york-runtime` / split Windows build | Native C++ CPU methods, noise and primitives, under `qiskit_aer_york_runtime` | Qiskit, NumPy, SciPy, psutil, dateutil |
| `qiskit-aer-york-compat` / `compat` | Legacy `qiskit_aer` import aliases | Exact York runtime; no second copy of the native controller |

See [Nature/PySCF compatibility](NATURE_COMPATIBILITY.md) for portable integral
input and native Windows execution. Chemistry runtimes never become
mandatory dependencies of the core or Nature's mapping integration.

The core's `Toolkit` facade composes optional integrations/drivers and simulators.
See [data flow and measured optimizations](DATA_FLOW.md) for the packed binary
PySCF/Nature route, explicit mapped reuse and CPU/GPU transfer caches.

The core wheel contains no C++ sources, native library, circuit framework or SDK.
Installing an optional integration can still bring its own substantial dependencies.
The native runtime is currently one complete Aer bundle: its C++ simulation methods
are not individually packaged. Splitting those native methods would require a
separate native ABI and build refactor. New engines and integrations can already
be delivered independently through the public plugin contract.

## Install incrementally

```text
python -m pip install ./core
```

At this point `from qiskit_aer_york import Simulator, plugins` works, and
`plugins()` is empty. Running an uninstalled engine raises an installation hint.
There is no implicit download or silent CPU fallback.

Add ideal CPU simulation:

```text
python -m pip install ./core ./integrations/qiskit ./engines/statevector
```

```python
from qiskit import QuantumCircuit
from qiskit_aer_york import Simulator, load_plugin, plugins

circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)
circuit.measure_all()

simulator = Simulator("statevector")
print(simulator.run(circuit, shots=1024).result().get_counts())
print(plugins())  # Reads metadata; does not initialize other engines.

qiskit = load_plugin("qiskit", "integration")
sampler = qiskit.sampler(simulator)
print(sampler.run([circuit], shots=128).result()[0].data.meas.get_counts())
```

Add cross-vendor GPU simulation, independently of the CPU engine:

```text
python -m pip install ./core ./integrations/qiskit ./accelerators/opencl
```

```python
simulator = Simulator(
    "opencl", engine_options={"vendor": "intel"}, precision="single"
)
# Other vendor selectors: "nvidia", "amd". FP64-capable devices can use "double".
print(simulator.run(circuit, shots=1024).result().get_counts())
```

For NVIDIA CUDA:

```text
python -m pip install ./core ./integrations/qiskit "./accelerators/cupy[cuda12]"
```

Select `Simulator("cuda", engine_options={"device_id": "0"})`. For AMD ROCm,
install `./accelerators/cupy` with the core/integration and a compatible CuPy HIP
build separately, then select `Simulator("rocm")`. A CUDA CuPy build is rejected
by the ROCm engine. See [GPU runtime and hardware limits](accelerators/README.md).

The Python packages are portable. Individual SDKs and vendor drivers determine
which GPU paths work on an OS; ROCm support on every Windows GPU is not promised.

Use the [Windows native preset](WINDOWS_NATIVE.md) with `--native` and a trusted
wheel set for `Simulator("native-aer", method="density_matrix")`. The optional
`--compat` preset also supplies the old import paths. The bridge accepts the
earlier standalone York CPU wheel for migration, but rejects mixed or official
Aer owners. Use separate environments for legacy and upstream comparisons.
Lightweight plugins own separate namespaces and run without either full engine.

## Discover capabilities without loading SDKs

```python
from qiskit_aer_york import Toolkit
toolkit = Toolkit()
for kind, entries in toolkit.inventory().items():
    for entry in entries:
        print(kind, entry.name, entry.version, entry.compatible, entry.capabilities)
print(toolkit.describe("statevector").api_version)
```

These are static declarations, not a GPU or chemistry availability probe.
For example the CuPy wheel advertises CUDA and HIP, but a CUDA installation
does not supply HIP. Actual jobs must still verify device and precision.
The wheel may include `york-plugin.json` as package data at the root of its
entry point's import package, recorded in that distribution's file list:

```json
{"api_version": 1, "engine": {"myengine": ["cpu", "statevector"]}}
```

Use the registered kind and name; capabilities are unique nonempty strings.
All first-party plugins ship descriptors. Legacy API-1 plugins without a file
remain usable (`compatible is None`). A conflicting name, malformed declaration
or unsupported API is rejected before calling the factory. The returned
object must still implement the advertised integer `api_version`.

## Independent engines in York 0.4

The CPU, CUDA and OpenCL paths and the optional legacy accelerator facade
share a planner and executor in the Qiskit integration. They do not invoke
the native Aer controller for unsupported operations. The core still has
zero mandatory runtime dependencies. See the [Windows examples](WINDOWS_NATIVE.md).

- `Simulator()` starts with ideal statevector evolution. With the default
  `method="automatic"`, a quantum noise model or inline Kraus channel
  selects density matrices. Readout errors alone do not require a density
  matrix. Explicit `method="statevector"` rejects quantum noise.
- `Simulator("density_matrix")` selects CPU mixed states. On a GPU choose
  `Simulator("cuda", method="density_matrix")` or the corresponding
  OpenCL backend. Matrix elements are stored in column-major order. Each
  unitary acts on row and conjugate column indices; local channels act on
  both together. The engine does not form a full-system superoperator.
- Unitary gates may target up to four qubits; transpile wider gates first.
  Use `qiskit_aer_york_qiskit.noise.NoiseModel` with `add_quantum_error`
  or `add_all_qubit_quantum_error` for one- or two-qubit CPTP channels.
  Local errors take precedence over defaults and successive quantum errors
  on the same key compose in order. Match the gate names **after** transpilation.
  Measurement quantum errors occur before collapse; reset/gate errors follow
  the operation. Single-bit readout matrices use rows = physical value,
  columns = reported value. Feedback sees the reported bit. Explicit Aer
  models with supported local errors can also be supplied. Custom noise passes,
  correlated readout errors and non-CPTP channels are outside this interface.
- Measurement, reset, nested if/else, switch, for/while, break and continue
  use mapped classical registers and Bool/Uint predicates. Each measured
  outcome groups shots with the same history. Sibling groups replay a shared
  prefix on one state instead of retaining an exponential number of states.
  Control flow and readout flips run on the host. The default step limit is
  10,000; `max_control_flow_steps` limits loop expansion and runtime jumps.
  Jobs exceeding the limit fail. The independent Python predicates and the
  separate C++ engine do not share an integer-width restriction.
- `save_statevector`, `save_density_matrix` and `save_expectation_value`
  are helpers in `qiskit_aer_york_qiskit`. Full states use circuit order.
  Use a density matrix or Pauli expectation after measurement/reset. Results
  after stochastic branches are averages weighted by observed shots, not an
  exact sum over every possible branch. Conditional, per-shot and in-block
  saves are rejected. Explicit state saves transfer the state to the host.
  Pauli expectation saves are distinct from the SDK's sampled BackendEstimatorV2.
- State storage grows as 2^n complex entries for pure states or 4^n for
  mixed states. `max_memory_mb` (default 1024) estimates working buffers,
  shot scratch space, saved arrays and requested memory before allocating
  states. It is not a process-wide bound on Python objects, SDK caches,
  plans, or the counts dictionary. Prefer observable-only results when
  possible. Device allocation limits are checked separately.

## Third-party plugins

Publish a separate wheel with one or more entry points. Entry-point names must
be unique in their group. Conflicts and API version mismatches raise errors.

```toml
[project.entry-points."qiskit_aer_york.engines"]
my_engine = "my_package:Engine"

[project.entry-points."qiskit_aer_york.integrations"]
my_framework = "my_package:Integration"

[project.entry-points."qiskit_aer_york.drivers"]
my_chemistry_driver = "my_package:Driver"
```

An engine factory implements `api_version = 1` and `create_backend(**options)`;
the backend must implement `run(...)`. The engine defines its input/job/result
types. Qiskit-compatible engines return a `BackendV2`, allowing the optional
Qiskit integration to provide its primitives. An integration factory implements
`api_version = 1` and its framework-specific methods. The core contains no Qiskit
type checks. `load_plugin(name, kind="integration")` loads a selected integration.

CPU and GPU implementations can additionally reuse `StatevectorBackend` by
providing `create_state(num_qubits, precision, options)` and states implementing
`apply(matrix, qubits)`, `to_host()`, `finish()` and actual-device `metadata`.
This adapter belongs to the optional Qiskit package, keeping that protocol and
its matrix dependencies out of the core.

## Validation

`python tools/york_modular_ci.py` builds nine independent wheels, inspects their
metadata, installs the core alone in a clean environment, then installs the
light engines in another clean environment without native Aer. It tests CPU
evolution against independent Qiskit references, sampling, parameter/register
mapping and Qiskit primitives. Windows x64 CI runs this on CPython 3.12 and
also checks Nature without PySCF, array ownership and transport, and a reproducible
benchmark. Linux diagnostics are available by manual selection. The Windows
report requires results for both the lightweight and full York backends.

`tools/york_modular_gpu_smoke.py` requires native Aer to be absent and runs strict
physical-device reference tests. Install the CPU statevector plugin too for its
coexistence check. Missing hardware is an error. NVIDIA Windows CUDA/OpenCL and
Intel Windows OpenCL have local hardware evidence; AMD hardware remains untested.
