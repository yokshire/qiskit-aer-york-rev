# Licensed under the Apache License, Version 2.0.
"""Native Windows/Linux OpenCL execution on NVIDIA, AMD and Intel GPUs."""

import numpy as np
from collections import OrderedDict
from threading import Lock

from qiskit_aer_york_qiskit.readout import DeviceReadout, kernel_source

KERNEL = r"""
{extension}
typedef {real} real_t;
typedef {real}2 complex_t;
__kernel void apply_matrix(__global const complex_t *input,
                           __global complex_t *output,
                           __global const complex_t *matrix,
                           __global const int *qubits,
                           const int width, const ulong size) {{
    ulong index = get_global_id(0);
    if (index >= size) return;
    ulong base = index;
    int row = 0;
    for (int q = 0; q < width; ++q) {{
        row |= ((index >> qubits[q]) & 1UL) << q;
        base &= ~(1UL << qubits[q]);
    }}
    complex_t sum = (complex_t)(0, 0);
    for (int column = 0; column < (1 << width); ++column) {{
        ulong source = base;
        for (int q = 0; q < width; ++q)
            source |= ((ulong)((column >> q) & 1)) << qubits[q];
        complex_t a = matrix[row * (1 << width) + column], b = input[source];
        sum += (complex_t)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }}
    output[index] = sum;
}}
"""


def _vendor(raw):
    raw = raw.lower()
    if "nvidia" in raw:
        return "nvidia"
    if "amd" in raw or "advanced micro" in raw:
        return "amd"
    if "intel" in raw:
        return "intel"
    return raw


class OpenCLProvider:
    """Accelerator API 1 provider. Only GPU devices are exposed."""

    api_version = 1
    york_mixed_state = True

    def __init__(self):
        import pyopencl

        self.cl = pyopencl
        self._programs = {}
        self._compile_lock = Lock()

    def _program(self, device, precision):
        """Share only immutable compiled code. Each live state owns its queue and kernels."""
        key = (device.int_ptr, precision)
        with self._compile_lock:
            if key not in self._programs:
                context = self.cl.Context([device])
                double = precision == "double"
                source = KERNEL.format(
                    extension="#pragma OPENCL EXTENSION cl_khr_fp64 : enable" if double else "",
                    real="double" if double else "float",
                )
                program = self.cl.Program(context, source + kernel_source("opencl")).build()
                self._programs[key] = (context, program)
            return self._programs[key]

    def _devices(self):
        devices = []
        for platform_index, platform in enumerate(self.cl.get_platforms()):
            for device_index, device in enumerate(platform.get_devices()):
                if device.type & self.cl.device_type.GPU:
                    devices.append((f"{platform_index}:{device_index}", device))
        return devices

    def devices(self):
        """Return stable-in-process IDs, driver details and precision capabilities."""
        return [self._info(device_id, device) for device_id, device in self._devices()]

    @staticmethod
    def _info(device_id, device):
        return {
            "device_id": device_id,
            "name": device.name.strip(),
            "vendor": _vendor(device.vendor),
            "device": "GPU",
            "runtime": "OpenCL",
            "driver_version": device.driver_version,
            "fp64": bool(device.double_fp_config),
            "global_memory_bytes": int(device.global_mem_size),
        }

    def create_state(self, num_qubits, precision, options):
        unknown = set(options) - {"vendor", "device_id"}
        if unknown:
            raise ValueError(f"Unknown OpenCL device options: {sorted(unknown)}")
        devices = self._devices()
        vendor = options.get("vendor")
        if vendor is not None:
            devices = [(key, dev) for key, dev in devices if _vendor(dev.vendor) == vendor.lower()]
        device_id = options.get("device_id")
        if device_id is not None:
            devices = [(key, dev) for key, dev in devices if key == str(device_id)]
        if not devices:
            raise RuntimeError(f"No OpenCL GPU matches {options}; CPU fallback is disabled")
        if precision == "double":
            devices = [(key, dev) for key, dev in devices if dev.double_fp_config]
            if not devices:
                raise RuntimeError("Selected GPU lacks FP64; explicitly choose precision='single'")
        device_id, device = devices[0]
        return _State(self, device, self._info(device_id, device), num_qubits, precision)


class OpenCLEngine:
    """Core engine factory; the full Aer native bundle is optional."""

    api_version = 1

    def create_backend(self, **options):
        from qiskit_aer_york_qiskit import StatevectorBackend

        return StatevectorBackend(OpenCLProvider(), engine="opencl", device="GPU", **options)


class _State(DeviceReadout):
    def __init__(self, provider, device, metadata, num_qubits, precision):
        self.cl = cl = provider.cl
        self.metadata = metadata
        self.dtype = np.complex128 if precision == "double" else np.complex64
        self.real_dtype = np.float64 if precision == "double" else np.float32
        self.size = 1 << num_qubits
        self._matrices = OrderedDict()
        self.metadata = dict(metadata, matrix_uploads=0, matrix_upload_hits=0)
        size_bytes = self.size * np.dtype(self.dtype).itemsize
        if size_bytes > device.max_mem_alloc_size or 2 * size_bytes + 4112 > device.global_mem_size:
            raise MemoryError("Statevector exceeds selected GPU memory limits")
        self._cache_limit = min(32, max(1, (device.global_mem_size - 2 * size_bytes) // 4112))
        self.context, program = provider._program(device, precision)
        self.queue = cl.CommandQueue(self.context)
        self.kernel = cl.Kernel(program, "apply_matrix")
        self._kernels = {
            name: cl.Kernel(program, name)
            for name in ("weights", "pauli_terms", "reduce_level", "draw_samples")
        }
        flags = cl.mem_flags
        self.current = cl.Buffer(self.context, flags.READ_WRITE, size=size_bytes)
        self.spare = cl.Buffer(self.context, flags.READ_WRITE, size=size_bytes)
        self.reset_zero()

    def reset_zero(self):
        self.cl.enqueue_fill_buffer(self.queue, self.current, self.dtype(0), 0, self.current.size)
        self.cl.enqueue_fill_buffer(
            self.queue, self.current, self.dtype(1), 0, np.dtype(self.dtype).itemsize
        )

    def _upload(self, host):
        flags = self.cl.mem_flags
        return self.cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=host)

    def _launch(self, name, size, *args):
        self._kernels[name](self.queue, (size,), None, *args)

    def _scalar(self):
        value = np.empty(1, dtype=self.real_dtype)
        self.cl.enqueue_copy(self.queue, value, self.spare, src_offset=value.itemsize).wait()
        return float(value[0])

    def _draw(self, n, draws):
        cl = self.cl
        flags = cl.mem_flags
        source = cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=draws)
        samples = np.empty(len(draws), dtype=np.uint64)
        target = cl.Buffer(self.context, flags.WRITE_ONLY, size=samples.nbytes)
        self._launch(
            "draw_samples",
            len(draws),
            self.spare,
            source,
            target,
            np.uint64(n),
            np.uint64(len(draws)),
        )
        cl.enqueue_copy(self.queue, samples, target).wait()
        return samples

    def apply(self, matrix, qubits):
        cl = self.cl
        matrix = np.ascontiguousarray(matrix, dtype=self.dtype)
        qubits_array = np.asarray(qubits, dtype=np.int32)
        flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
        key = (tuple(qubits), matrix.shape, matrix.tobytes())
        if key in self._matrices:
            matrix_buffer, qubits_buffer = self._matrices.pop(key)
            self.metadata["matrix_upload_hits"] += 1
        else:
            if len(self._matrices) >= self._cache_limit:
                self._matrices.popitem(last=False)
            matrix_buffer = cl.Buffer(self.context, flags, hostbuf=matrix)
            qubits_buffer = cl.Buffer(self.context, flags, hostbuf=qubits_array)
            self.metadata["matrix_uploads"] += 1
        self._matrices[key] = (matrix_buffer, qubits_buffer)
        self.kernel(
            self.queue,
            (self.size,),
            None,
            self.current,
            self.spare,
            matrix_buffer,
            qubits_buffer,
            np.int32(len(qubits)),
            np.uint64(self.size),
        )
        self.current, self.spare = self.spare, self.current

    def to_host(self):
        output = np.empty(self.size, dtype=self.dtype)
        self.cl.enqueue_copy(self.queue, output, self.current).wait()
        return output

    def finish(self):
        self.queue.finish()
