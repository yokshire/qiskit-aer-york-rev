# Qiskit Aer York Revision

[![Compatibility and review](https://github.com/yokshire/qiskit-aer-york-rev/actions/workflows/york-compatibility.yml/badge.svg)](https://github.com/yokshire/qiskit-aer-york-rev/actions/workflows/york-compatibility.yml)

An unofficial independent customization of Qiskit Aer, now organized around a
**dependency-free core and separately installed engines/integrations**. It is
not an IBM/Qiskit-endorsed release. No York package is published to PyPI yet.

For a **Windows x64 environment without WSL**, see [Windows native setup](WINDOWS_NATIVE.md)
or [한국어 설치 안내](START-WINDOWS.ko.md).
From this checkout, `py -3.12 -I tools/york_windows.py install` creates a private
environment with Qiskit, York's CPU statevector engine and Algorithms. **No
official Aer or native C++ wheel is installed by default.** The command checks
Bell sampling, Grover, VQE and QAOA. Add `--features algorithms chemistry` for
native PySCF. GPU engines and old Aer imports are separate choices.

Install only the registry and lazy dispatcher first:

```text
python -m pip install ./core
```

This installs `qiskit-aer-york-core` and the `qiskit_aer_york` namespace, with
**zero mandatory runtime dependencies**. Qiskit, NumPy, SciPy, native Aer, CPU
simulation code and GPU SDKs are absent from this default installation.

Add the functionality you need, for example ideal CPU circuit simulation:

```text
python -m pip install ./core ./integrations/qiskit ./engines/statevector
```

```python
from qiskit import QuantumCircuit
from qiskit_aer_york import Simulator

circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)
circuit.measure_all()
print(Simulator("statevector").run(circuit, shots=1024).result().get_counts())
```

Qiskit integration, CPU statevector, OpenCL GPU, CUDA/ROCm GPU and the full
native Aer bridge are independent wheels. GPU engines run **without installing
the full Aer CPU bundle**. Windows x64 is the supported native target. GPU
support depends on the selected runtime, hardware and driver.

York 0.4 also runs mixed states, one- and two-qubit noise channels, reset,
mid-circuit measurements and classical feedback without native Aer. Use
`Simulator("density_matrix")` on CPU or select `method="density_matrix"`
on the CUDA/OpenCL plugin. See [research examples](WINDOWS_NATIVE.md).
The GPU builds probability trees, selects samples and reduces Pauli sums;
the CPU supplies seeded uniforms, manages branches and formats results.

See [package boundaries, installation and extension API](MODULAR_ARCHITECTURE.md)
and [GPU runtime/hardware support](accelerators/README.md). The native plugin
uses a separately selected C++ wheel; its methods are not yet individually
distributed. Unsupported independent-engine operations
fail explicitly and do not select another engine automatically.

Qiskit Nature data/mapping and PySCF calculation are separate optional plugins.
Windows x64 can run PySCF from its official wheel, map with Nature, and simulate
locally without WSL. Existing FCIDump input needs no chemistry SDK. See
[Nature/PySCF compatibility and installation](NATURE_COMPATIBILITY.md).

The lightweight `Toolkit` facade connects these plugins. A separate data wheel
provides packed molecular arrays, binary worker transport and memory-mapped
reuse; shared circuit execution reduces repeated matrix validation, GPU uploads
and host state transfers. See [data flow, examples and measurements](DATA_FLOW.md).

## Optional native engine and legacy imports

With a trusted [Windows wheel set](WINDOWS_NATIVE.md), select `--native` to
run `Simulator("native-aer")` with noise and dynamic circuits. This loads
`qiskit_aer_york_runtime`, not `qiskit_aer`. Select `--compat` instead to
also support existing `from qiskit_aer import AerSimulator` scripts. Keep
upstream comparisons (`--upstream`) in a separate environment. The old
standalone `qiskit-aer-york-rev` wheel remains a migration option.

In a clean source checkout with the platform's C++ compiler and development
libraries installed, build and verify that bundle using:

```text
py -3.12 tools/york_build.py --split-windows --qiskit 2.6.3 --runtime 0.53.0
```

CI targets **Windows x64 with CPython 3.12** on PRs, main pushes and scheduled runs.
It verifies the native York wheel, Qiskit algorithms, PySCF, and a separate
lightweight installation without native Aer. Choose `linux` in **Run workflow**
for the optional Linux Python matrix and CUDA packaging checks. A successful
Windows run makes no claims about other platforms or physical GPU execution. See
[York maintenance and automation](YORK_REVISION.md) for evidence and prerequisites.

## Original upstream documentation

The following section is retained from Qiskit Aer for provenance. Its badges,
installation commands, maintenance policy, and contribution links refer to
**upstream**, not to this independent project.

# Aer - high performance quantum circuit simulation for Qiskit

[![License](https://img.shields.io/github/license/Qiskit/qiskit-aer.svg?style=popout-square)](https://opensource.org/licenses/Apache-2.0)
[![Build](https://github.com/Qiskit/qiskit-aer/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/Qiskit/qiskit-aer/actions/workflows/build.yml)
[![Tests](https://github.com/Qiskit/qiskit-aer/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Qiskit/qiskit-aer/actions/workflows/tests.yml)
[![](https://img.shields.io/github/release/Qiskit/qiskit-aer.svg?style=popout-square)](https://github.com/Qiskit/qiskit-aer/releases)
[![](https://img.shields.io/pypi/dm/qiskit-aer.svg?style=popout-square)](https://pypi.org/project/qiskit-aer/)
[![Qiskit Ecosystem](https://qisk.it/e-474599a7)](https://qisk.it/e)

**Aer** is a high performance simulator for quantum circuits written in Qiskit, that includes realistic noise models.

| :exclamation:  **Reduced Maintenance Mode**  |
|----------------------------------------------|
| Aer is currently operating under **reduced maintenance**. The maintainers are only able to address **critical bug fixes**. Feature requests and non-critical enhancements have been placed in the backlog and will be revisited as capacity allows. |


## Installation

We encourage installing Aer via the pip tool (a python package manager):

```bash
pip install qiskit-aer
```

Pip will handle all dependencies automatically for us, and you will always install the latest (and well-tested) version.

To install from source, follow the instructions in the [contribution guidelines](CONTRIBUTING.md).

## Installing GPU support

In order to install and run the GPU supported simulators on Linux, you need CUDA&reg; 11.2 or newer previously installed.
CUDA&reg; itself would require a set of specific GPU drivers. Please follow CUDA&reg; installation procedure in the NVIDIA&reg; [web](https://www.nvidia.com/drivers).

If you want to install our GPU supported simulators, you have to install this other package:

```bash
pip install qiskit-aer-gpu
```

The package above is for CUDA&reg; 12, so if your system has CUDA&reg; 11 installed, install separate package:
```bash
pip install qiskit-aer-gpu-cu11
```

This will overwrite your current `qiskit-aer` package installation giving you
the same functionality found in the canonical `qiskit-aer` package, plus the
ability to run the GPU supported simulators: statevector, density matrix, and unitary.

**Note**: This package is only available on x86_64 Linux. For other platforms
that have CUDA support, you will have to build from source. You can refer to
the [contributing guide](CONTRIBUTING.md#building-with-gpu-support)
for instructions on doing this.

## Simulating your first Qiskit circuit with Aer
Now that you have Aer installed, you can start simulating quantum circuits using primitives and noise models. Here is a basic example:

```
$ python
```

```python
from qiskit import transpile
from qiskit.circuit.library import RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator

sim = AerSimulator()
# --------------------------
# Simulating using estimator
#---------------------------
from qiskit_aer.primitives import EstimatorV2

psi1 = transpile(RealAmplitudes(num_qubits=2, reps=2), sim, optimization_level=0)
psi2 = transpile(RealAmplitudes(num_qubits=2, reps=3), sim, optimization_level=0)

H1 = SparsePauliOp.from_list([("II", 1), ("IZ", 2), ("XI", 3)])
H2 = SparsePauliOp.from_list([("IZ", 1)])
H3 = SparsePauliOp.from_list([("ZI", 1), ("ZZ", 1)])

theta1 = [0, 1, 1, 2, 3, 5]
theta2 = [0, 1, 1, 2, 3, 5, 8, 13]
theta3 = [1, 2, 3, 4, 5, 6]

estimator = EstimatorV2()

# calculate [ [<psi1(theta1)|H1|psi1(theta1)>,
#              <psi1(theta3)|H3|psi1(theta3)>],
#             [<psi2(theta2)|H2|psi2(theta2)>] ]
job = estimator.run(
    [
        (psi1, [H1, H3], [theta1, theta3]),
        (psi2, H2, theta2)
    ],
    precision=0.01
)
result = job.result()
print(f"expectation values : psi1 = {result[0].data.evs}, psi2 = {result[1].data.evs}")

# --------------------------
# Simulating using sampler
# --------------------------
from qiskit_aer.primitives import SamplerV2
from qiskit import QuantumCircuit

# create a Bell circuit
bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()

# create two parameterized circuits
pqc = RealAmplitudes(num_qubits=2, reps=2)
pqc.measure_all()
pqc = transpile(pqc, sim, optimization_level=0)
pqc2 = RealAmplitudes(num_qubits=2, reps=3)
pqc2.measure_all()
pqc2 = transpile(pqc2, sim, optimization_level=0)

theta1 = [0, 1, 1, 2, 3, 5]
theta2 = [0, 1, 2, 3, 4, 5, 6, 7]

# initialization of the sampler
sampler = SamplerV2()

# collect 128 shots from the Bell circuit
job = sampler.run([bell], shots=128)
job_result = job.result()
print(f"counts for Bell circuit : {job_result[0].data.meas.get_counts()}")
 
# run a sampler job on the parameterized circuits
job2 = sampler.run([(pqc, theta1), (pqc2, theta2)])
job_result = job2.result()
print(f"counts for parameterized circuit : {job_result[0].data.meas.get_counts()}")

# --------------------------------------------------
# Simulating with noise model from actual hardware
# --------------------------------------------------
from qiskit_ibm_runtime import QiskitRuntimeService
provider = QiskitRuntimeService()
backend = provider.least_busy()

# create sampler from the actual backend
sampler = SamplerV2.from_backend(backend)

# run a sampler job on the parameterized circuits with noise model of the actual hardware
bell_t = transpile(bell, AerSimulator(basis_gates=backend.basis_gates), optimization_level=0)
job3 = sampler.run([bell_t], shots=128)
job_result = job3.result()
print(f"counts for Bell circuit w/noise: {job_result[0].data.meas.get_counts()}")
```

## Contribution Guidelines

If you'd like to contribute to Aer, please take a look at our
[contribution guidelines](CONTRIBUTING.md). This project adheres to Qiskit's [code of conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

We use [GitHub issues](https://github.com/Qiskit/qiskit-aer/issues) for tracking requests and bugs. Please use our [slack](https://qiskit.slack.com) for discussion and simple questions. To join our Slack community use the [link](https://qiskit.slack.com/join/shared_invite/zt-fybmq791-hYRopcSH6YetxycNPXgv~A#/) or submit a [request to join](https://qisk.it/join-slack) the Qiskit slack workspace. For questions that are more suited for a forum, we use the Qiskit tag in the [Stack Exchange](https://quantumcomputing.stackexchange.com/questions/tagged/qiskit).

## Next Steps

Now you're set up and ready to check out some of the other examples from the [Aer documentation](https://qiskit.github.io/qiskit-aer/).

## Authors and Citation

Aer is the work of [many people](https://github.com/Qiskit/qiskit-aer/graphs/contributors) who contribute to the project at different levels.
If you use Qiskit, please cite as per the included [BibTeX file](https://github.com/Qiskit/qiskit/blob/main/CITATION.bib).

## License

[Apache License 2.0](LICENSE.txt)
