# York 0.4 — Windows에서 시작하기

Windows x64용 Python 3.12가 필요합니다. WSL, Visual Studio, IBM 계정은
필요하지 않습니다. York wheel 11개는 압축 파일에 들어 있으며 Qiskit 등
외부 의존성은 설치할 때 내려받습니다. 공개 PyPI 릴리스가 아닌 검증용
빌드입니다. 출처를 확인한 파일만 사용하세요.

## 1. 기본 설치

ZIP을 새 폴더에 풀고 `tools`, `wheels`가 보이는 위치에서 PowerShell을 엽니다.
소스 저장소에서도 같은 명령을 쓸 수 있습니다. 소스만 있는 경우 Python
플러그인은 직접 빌드되며, 전체 C++ 엔진을 쓰려면 별도 wheel이 필요합니다.

```powershell
py -3.12 -I tools/york_windows.py install
.\.venv-windows\Scripts\python.exe -I -c "from qiskit_aer_york import Toolkit; print(Toolkit().inventory())"
```

기본 설치는 공식 Aer 없이 York CPU 상태벡터 엔진으로 Bell, Grover,
VQE, QAOA를 확인하고 독립 밀도행렬·감쇠·관측값·측정 피드백을 검사합니다.
설치가 성공하면 IDE에서
`.venv-windows\Scripts\python.exe`를 선택하세요. 소스 폴더에서 직접
노트북을 열면 설치된 패키지 대신 소스가 우선될 수 있습니다.

## 2. 연구에 필요한 구성 선택

각 명령은 새 가상환경을 만듭니다. 이미 있는 환경을 덮어쓰지 않습니다.
`--features`는 기본 목록을 대체하므로 알고리즘이 필요하면 함께 적어 주세요.

```powershell
# PySCF + Nature + 머신러닝 + SQD, 공식 Aer 불필요
py -3.12 -I tools/york_windows.py install --venv env-science --features algorithms chemistry ml sqd --output artifacts/science.json

# NVIDIA CUDA 12 + PySCF
py -3.12 -I tools/york_windows.py install --venv env-cuda --features algorithms chemistry cuda12 --output artifacts/cuda.json

# OpenCL GPU
py -3.12 -I tools/york_windows.py install --venv env-opencl --features algorithms opencl --output artifacts/opencl.json

# 기존 Aer의 전체 C++ CPU 엔진이 추가로 필요한 경우
py -3.12 -I tools/york_windows.py install --native --venv env-native --output artifacts/native.json

# 기존 qiskit_aer 스크립트와 IBM Runtime 로컬 모드
py -3.12 -I tools/york_windows.py install --compat --venv env-compat --features algorithms runtime --output artifacts/compat.json
```

`from qiskit_aer_york import Simulator`로 시작합니다. 기본은 `Simulator()`,
전체 엔진은 `Simulator("native-aer")`, NVIDIA는 `Simulator("cuda")`,
Intel 내장 GPU는 `Simulator("opencl", precision="single", engine_options={"vendor":"intel"})`을
사용합니다. GPU 드라이버는 별도입니다. 게이트 연산, 표본 선택과 Pauli 기대값
합산은 GPU가 맡습니다. 시드 난수 생성, 고전 비트 정리와 분기 제어는 CPU가
맡습니다. 미지원 동작을 CPU 엔진으로 자동 전환하지 않습니다.

## 3. 독립 엔진으로 혼합 상태와 피드백 실행

```python
from qiskit import QuantumCircuit
from qiskit_aer_york import Simulator
from qiskit_aer_york_qiskit import save_expectation_value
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
sim = Simulator("density_matrix")  # NVIDIA: Simulator("cuda", method="density_matrix")
r = sim.run(q, noise_model=noise, shots=1024, seed_simulator=91).result()
print(r.data()["expectation_value"], r.get_counts())
```

기대값은 −0.5이고, 측정 결과는 00과 11입니다. 전체 밀도행렬 저장에는 메모리가
많이 필요하므로 에너지만 필요하면 기대값만 요청하세요. 장치 검증은
`python -I tools/york_research_smoke.py --engine cuda --vendor nvidia --output cuda.json`처럼
설치한 환경의 Python으로 실행합니다. 기본 CPU는 장치 옵션을 생략하세요.

기존 `from qiskit_aer import AerSimulator`는 `--compat`를 선택하세요.
비교용 공식 Aer는 `--upstream`으로 별도 환경에 설치하세요.
업데이트할 때는 새 ZIP과 새 환경에서 검사를 마친 뒤 IDE 인터프리터만
바꾸면 이전 환경으로 돌아갈 수 있습니다. wheel을 개별 교체하지 마세요.

상세 예제와 검사 방법: [Windows 설치](WINDOWS_NATIVE.md) ·
[모듈 구조](MODULAR_ARCHITECTURE.md) · [GPU 조건](accelerators/README.md).
