# Licensed under the Apache License, Version 2.0.
"""Lightweight plugin dispatch. Importing this package loads only the stdlib."""

from dataclasses import dataclass
from importlib import metadata
import json
import threading

API_VERSION = 1
__version__ = metadata.version("qiskit-aer-york-core")
GROUPS = {
    "engine": "qiskit_aer_york.engines",
    "integration": "qiskit_aer_york.integrations",
    "driver": "qiskit_aer_york.drivers",
}
INSTALL_HINTS = {
    "data": "qiskit-aer-york-core[data]",
    "statevector": "qiskit-aer-york-core[statevector]",
    "density_matrix": "qiskit-aer-york-core[statevector]",
    "native-aer": "qiskit-aer-york-core[native]",
    "opencl": "qiskit-aer-york-core[opencl]",
    "cuda": "qiskit-aer-york-core[cuda12]",
    "rocm": "qiskit-aer-york-core[rocm] (plus a compatible CuPy HIP build)",
    "qiskit": "qiskit-aer-york-core[qiskit]",
    "nature": "qiskit-aer-york-core[nature]",
    "pyscf": "qiskit-aer-york-pyscf with PySCF in a supported worker environment",
}


class PluginError(RuntimeError):
    """A requested plugin cannot be used."""


class MissingPluginError(PluginError):
    """The selected plugin is not installed."""


class SimulationError(RuntimeError):
    """The selected engine cannot execute the requested operation."""


@dataclass(frozen=True)
class PluginInfo:
    """A static declaration, not a device probe or a guarantee of installed SDKs."""

    name: str
    kind: str
    distribution: str | None
    version: str | None
    api_version: int | None = None
    capabilities: tuple[str, ...] = ()

    @property
    def compatible(self):
        """None means an older plugin only advertises its API at load time."""
        return None if self.api_version is None else self.api_version == API_VERSION


def _entries(kind):
    if kind not in GROUPS:
        raise ValueError(f"Unknown plugin kind {kind!r}; choose from {tuple(GROUPS)}")
    return tuple(metadata.entry_points(group=GROUPS[kind]))


def _describe(entry, kind):
    dist = entry.dist
    name = dist.metadata.get("Name") if dist else None
    version = dist.version if dist else None
    info = PluginInfo(entry.name, kind, name, version)
    # Only read a descriptor recorded by the distribution owning this entry.
    # In particular do not import its parent package via importlib.resources.
    if not dist or not isinstance(entry.module, str):
        return info
    filename = entry.module.split(".")[0] + "/york-plugin.json"
    file = next((f for f in dist.files or () if str(f) == filename), None)
    if file is None:
        return info
    try:
        declared = json.loads(file.read_text(encoding="utf-8"))
        api = declared["api_version"]
        features = declared[kind][entry.name]
        if (
            type(api) is not int
            or api < 1
            or not isinstance(features, list)
            or not all(isinstance(c, str) and c.strip() == c and c for c in features)
            or len(set(features)) != len(features)
        ):
            raise ValueError("invalid API version or capabilities")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise PluginError(f"Invalid {filename} for {kind} {entry.name!r}: {exc}") from exc
    return PluginInfo(entry.name, kind, name, version, api, tuple(features))


def plugins(kind="engine"):
    """Inspect installed entry-point metadata without importing plugin code."""
    result = [_describe(entry, kind) for entry in _entries(kind)]
    return tuple(sorted(result, key=lambda item: (item.name, item.distribution or "")))


def _entry(name, kind):
    matches = [entry for entry in _entries(kind) if entry.name == name]
    if not matches:
        hint = INSTALL_HINTS.get(name, f"a distribution providing {GROUPS[kind]}:{name}")
        raise MissingPluginError(f"Plugin {name!r} is not installed. Install {hint} explicitly.")
    if len(matches) != 1:
        raise PluginError(f"Multiple distributions provide plugin {name!r}; remove the ambiguity")
    return matches[0]


def describe_plugin(name, kind="engine"):
    """Return one unambiguous declaration without running the factory."""
    return _describe(_entry(name, kind), kind)


def load_plugin(name, kind="engine"):
    """Load exactly the requested API-1 factory; never install or fall back."""
    entry = _entry(name, kind)
    info = _describe(entry, kind)
    if info.compatible is False:
        raise PluginError(
            f"Plugin {name!r} declares API {info.api_version}; need API {API_VERSION}"
        )
    try:
        factory = entry.load()
        plugin = factory()
    except Exception as exc:
        raise PluginError(f"Cannot load plugin {name!r}: {exc}") from exc
    version = getattr(plugin, "api_version", None)
    if type(version) is not int or version != API_VERSION:
        raise PluginError(f"Plugin {name!r} must implement API {API_VERSION}")
    return plugin


class Toolkit:
    """One lazy registry for optional data, molecular drivers and execution engines.

    Constructing a toolkit or inspecting its inventory never loads any SDK.
    Integrations/drivers are reused within this toolkit; simulators own their
    independent engine settings and jobs. No implicit installation or fallback.
    """

    def __init__(self):
        self._plugins = {}
        self._lock = threading.RLock()

    def inventory(self):
        return {kind: plugins(kind) for kind in GROUPS}

    def describe(self, name, kind="engine"):
        return describe_plugin(name, kind)

    def _plugin(self, name, kind):
        with self._lock:
            key = (kind, name)
            if key not in self._plugins:
                self._plugins[key] = load_plugin(name, kind)
            return self._plugins[key]

    def integration(self, name):
        return self._plugin(name, "integration")

    def driver(self, name):
        return self._plugin(name, "driver")

    def simulator(self, engine="statevector", **options):
        return Simulator(engine, **options)

    def molecule(self, driver="pyscf", **options):
        return self.integration("nature").from_driver(driver, **options)


class Simulator:
    """Lazy engine facade. The selected engine defines input, job and result types.

    Qiskit engine plugins accept QuantumCircuit and return Qiskit JobV1/Result.
    Other integrations can supply their own formats without changing the core.
    """

    def __init__(self, engine="statevector", **options):
        self.engine = engine
        self._options = dict(options)
        self._backend = None
        self._lock = threading.RLock()

    @property
    def backend(self):
        with self._lock:
            if self._backend is None:
                plugin = load_plugin(self.engine)
                create = getattr(plugin, "create_backend", None)
                if not callable(create):
                    raise PluginError(f"Engine {self.engine!r} has no create_backend()")
                try:
                    backend = create(**self._options)
                except Exception as exc:
                    raise PluginError(f"Cannot initialize engine {self.engine!r}: {exc}") from exc
                if not callable(getattr(backend, "run", None)):
                    raise PluginError(f"Engine {self.engine!r} returned a backend without run()")
                self._backend = backend
            return self._backend

    def run(self, *args, **options):
        return self.backend.run(*args, **options)

    def set_options(self, **options):
        with self._lock:
            if self._backend is not None:
                self._backend.set_options(**options)
            self._options.update(options)
        return self
