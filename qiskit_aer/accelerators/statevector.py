# Licensed under the Apache License, Version 2.0.
"""Legacy Aer job facade for the shared, separately installed York executor."""

from ..aererror import AerError
from ..jobs import AerJob
from . import load_accelerator


def submit_job(backend, circuits, parameter_binds, options):
    """Load the optional integration only for an explicit accelerator request."""
    options = dict(options)
    name = options.pop("accelerator")
    if options.pop("device", "GPU") != "GPU":
        raise AerError("An accelerator plugin requires device='GPU'")
    if "engine_options" in options:
        raise AerError("Use accelerator_options with the Aer adapter")
    options["engine_options"] = options.pop("accelerator_options", None)
    if options.get("memory") is None:
        options["memory"] = False
    if options.get("max_memory_mb") is None:
        options["max_memory_mb"] = 1024
    provider = load_accelerator(name)
    try:
        from qiskit_aer_york_qiskit.statevector import submit_job as submit
    except ImportError as exc:
        raise AerError("Install the matching York Qiskit integration with the GPU plugin") from exc
    return submit(
        backend,
        circuits,
        parameter_binds,
        options,
        provider=provider,
        accelerator=name,
        job_type=AerJob,
        error_type=AerError,
    )
