"""Explicit, allow-listed registry of pparse parser factories and classes.

Everything that is looked up by name (from XML, from a CLI flag, ...) must be
resolved through a ``TypeRegistry`` -- never through ``globals()``,
``locals()`` or ``importlib`` on an untrusted name.

- Parser factories are keyed by their package module name, e.g.
  ``"thirdparty.pparse.lazy.zip"`` -> ``configure_pparser``.
- Classes (``Data``, ``Extraction``, ``Node``, ``NodeContext`` subclasses,
  parser state base classes, ...) are keyed by a canonical name
  (``module.qualname``) plus optional short aliases.

``default_registry()`` returns the built-in allow-list (core types plus every
parser package under ``thirdparty.pparse.lazy``).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional


class RegistryError(LookupError):
    """Raised when a name is not present in a ``TypeRegistry``."""


# Parser packages registered by default_registry(), in dependency order.
BUILTIN_PARSER_MODULES: List[str] = [
    "thirdparty.pparse.lazy.json",
    "thirdparty.pparse.lazy.zip",
    "thirdparty.pparse.lazy.gzip",
    "thirdparty.pparse.lazy.tar",
    "thirdparty.pparse.lazy.bzip2",
    "thirdparty.pparse.lazy.xz",
    "thirdparty.pparse.lazy.zlib",
    "thirdparty.pparse.lazy.lz4",
    "thirdparty.pparse.lazy.sevenzip",
    "thirdparty.pparse.lazy.rar",
    "thirdparty.pparse.lazy.pickle",
    "thirdparty.pparse.lazy.pytorch",
    "thirdparty.pparse.lazy.dl4j",
    "thirdparty.pparse.lazy.numpy",
    "thirdparty.pparse.lazy.mlnet",
    "thirdparty.pparse.lazy.nnabla",
    "thirdparty.pparse.lazy.nnabla.binary",
    "thirdparty.pparse.lazy.safetensors",
    "thirdparty.pparse.lazy.safetensors.index",
    "thirdparty.pparse.lazy.protobuf",
    "thirdparty.pparse.lazy.protobuf_text",
    "thirdparty.pparse.lazy.bigdl",
    "thirdparty.pparse.lazy.bigdl.weights",
    "thirdparty.pparse.lazy.tfrecord",
    "thirdparty.pparse.lazy.tf_table",
    "thirdparty.pparse.lazy.tensorstore_ocdbt",
    "thirdparty.pparse.lazy.xgboost",
    "thirdparty.pparse.lazy.zarr",
    "thirdparty.pparse.lazy.java_serialization",
    "thirdparty.pparse.lazy.om",
    "thirdparty.pparse.lazy.tensorrt",
    "thirdparty.pparse.lazy.cuda_fatbin",
    "thirdparty.pparse.lazy.flatbuffers",
    "thirdparty.pparse.lazy.gguf",
    "thirdparty.pparse.lazy.hailo",
    "thirdparty.pparse.lazy.onednn",
    "thirdparty.pparse.lazy.acuity",
    "thirdparty.pparse.lazy.tosa_json",
    "thirdparty.pparse.lazy.nnef",
    "thirdparty.pparse.lazy.darknet.cfg",
    "thirdparty.pparse.lazy.darknet",
    "thirdparty.pparse.lazy.paddle.tensors",
    "thirdparty.pparse.lazy.paddle",
    "thirdparty.pparse.lazy.paddle_lite",
    "thirdparty.pparse.lazy.imgdnn",
    "thirdparty.pparse.lazy.xml",
    "thirdparty.pparse.lazy.msgpack",
    "thirdparty.pparse.lazy.bson",
    "thirdparty.pparse.lazy.hdf5",
    "thirdparty.pparse.lazy.keras",
    "thirdparty.pparse.lazy.elf",
    "thirdparty.pparse.lazy.macho",
    "thirdparty.pparse.lazy.pe",
    "thirdparty.pparse.lazy.ubjson",
    "thirdparty.pparse.lazy.flexbuffers",
    "thirdparty.pparse.lazy.mlir",
    "thirdparty.pparse.lazy.jax_export",
    "thirdparty.pparse.lazy.litertlm",
    "thirdparty.pparse.lazy.mxnet",
    "thirdparty.pparse.lazy.nnc",
    "thirdparty.pparse.lazy.nnr",
    "thirdparty.pparse.lazy.tvm",
    "thirdparty.pparse.lazy.rknn",
    "thirdparty.pparse.lazy.lightgbm",
    "thirdparty.pparse.lazy.catboost",
    "thirdparty.pparse.lazy.espresso",
    "thirdparty.pparse.lazy.barracuda",
    "thirdparty.pparse.lazy.openvino",
    "thirdparty.pparse.lazy.qnn",
    "thirdparty.pparse.lazy.coreml",
    "thirdparty.pparse.lazy.flax",
    "thirdparty.pparse.lazy.transformers",
    "thirdparty.pparse.lazy.lasagne",
    "thirdparty.pparse.lazy.dot",
    "thirdparty.pparse.lazy.espdl",
    "thirdparty.pparse.lazy.dlc",
    "thirdparty.pparse.lazy.kmodel",
    "thirdparty.pparse.lazy.tengine",
    "thirdparty.pparse.lazy.megengine",
    "thirdparty.pparse.lazy.sklearn",
    "thirdparty.pparse.lazy.cntk",
    "thirdparty.pparse.lazy.uff",
    "thirdparty.pparse.lazy.mediapipe",
    "thirdparty.pparse.lazy.mslite",
    "thirdparty.pparse.lazy.tnn",
    "thirdparty.pparse.lazy.vnnmodel",
    "thirdparty.pparse.lazy.cambricon",
    "thirdparty.pparse.lazy.tf",
    "thirdparty.pparse.lazy.ncnn",
    "thirdparty.pparse.lazy.ncnn.weights",
    "thirdparty.pparse.lazy.torch7",
]


def canonical_name(cls: type) -> str:
    """Return the canonical registry name for ``cls`` (``module.qualname``)."""
    return f"{cls.__module__}.{cls.__qualname__}"


class TypeRegistry:
    """An allow-list mapping stable names to parser factories and classes."""


    def __init__(self) -> None:
        self._parsers: Dict[str, Callable[..., Any]] = {}
        self._infos: Dict[str, Any] = {}
        self._types: Dict[str, type] = {}
        self._names: Dict[type, str] = {}


    def copy(self) -> TypeRegistry:
        """Return an independent copy that can be extended or narrowed."""
        other = TypeRegistry()
        other._parsers = dict(self._parsers)
        other._infos = dict(self._infos)
        other._types = dict(self._types)
        other._names = dict(self._names)
        return other


    # ----- parsers -----
    def register_parser(self, module_name: str, factory: Callable[..., Any], info: Optional[Any] = None) -> None:
        """Register a parser package's ``configure_pparser`` factory.

        Args:
            module_name: The parser package name, e.g. ``"thirdparty.pparse.lazy.zip"``.
            factory: The ``configure_pparser`` callable.
            info: Identification metadata (``thirdparty.pparse.lib.identify.ParserInfo``);
                defaults to one with no probe (the parser never matches on its own).

        Raises:
            ValueError: If a different factory is already registered under the name.
        """
        from .identify import ParserInfo

        existing = self._parsers.get(module_name)
        if existing is not None and existing is not factory:
            raise ValueError(f"parser {module_name!r} already registered with a different factory")
        if info is not None and info.module != module_name:
            raise ValueError(f"ParserInfo.module {info.module!r} != {module_name!r}")
        self._parsers[module_name] = factory
        self._infos[module_name] = info if info is not None else ParserInfo(module_name)


    def info(self, module_name: str) -> Any:
        """Return the ``ParserInfo`` of a registered parser.

        Raises:
            RegistryError: If the parser is not registered.
        """
        self.parser(module_name)
        return self._infos[module_name]


    def subset(self, module_names: Any) -> TypeRegistry:
        """Return a copy with only the given parsers (all types are kept).

        Raises:
            RegistryError: If a name is not registered.
        """
        names = list(module_names)
        for name in names:
            self.parser(name)
        other = self.copy()
        other._parsers = {n: self._parsers[n] for n in names}
        other._infos = {n: self._infos[n] for n in names}
        return other


    def has_parser(self, module_name: str) -> bool:
        return module_name in self._parsers


    def parser(self, module_name: str) -> Callable[..., Any]:
        """Return the ``configure_pparser`` factory for ``module_name``.

        Raises:
            RegistryError: If the parser is not registered.
        """
        try:
            return self._parsers[module_name]
        except KeyError:
            known = ", ".join(sorted(self._parsers)) or "(none)"
            raise RegistryError(f"parser {module_name!r} is not registered; known parsers: {known}") from None


    def parsers(self) -> List[str]:
        return sorted(self._parsers)


    def parser_format_version(self, module_name: str) -> int:
        """Return the saved-state format version of a registered parser (default 1)."""
        return int(getattr(self.parser(module_name), "_pparse_format_version", 1))


    # ----- types -----
    def register_type(self, cls: type, *aliases: str) -> type:
        """Register ``cls`` under its canonical name and any ``aliases``.

        Args:
            cls: The class to allow.
            *aliases: Additional short names (e.g. ``"FileData"``).

        Returns:
            ``cls`` (so this can be used as a decorator).

        Raises:
            ValueError: If a name is already bound to a different class.
        """
        names = (canonical_name(cls), *aliases)
        # Check every name before registering any, so a conflict leaves no partial entry.
        for name in names:
            existing = self._types.get(name)
            if existing is not None and existing is not cls:
                raise ValueError(f"type name {name!r} already registered for {existing!r}")
        for name in names:
            self._types[name] = cls
        self._names.setdefault(cls, canonical_name(cls))
        return cls


    def has_type(self, name: str) -> bool:
        return name in self._types


    def type(self, name: str, base: Optional[type] = None) -> type:
        """Return the class registered as ``name``.

        Args:
            name: Canonical name or alias.
            base: If given, the class must be a subclass of ``base``.

        Raises:
            RegistryError: If the name is unknown or not a subclass of ``base``.
        """
        try:
            cls = self._types[name]
        except KeyError:
            raise RegistryError(f"type {name!r} is not registered") from None
        if base is not None and not issubclass(cls, base):
            raise RegistryError(f"type {name!r} ({cls!r}) is not a subclass of {base.__name__}")
        return cls


    def name_of(self, cls: type) -> str:
        """Return the canonical registered name of ``cls``.

        Raises:
            RegistryError: If ``cls`` is not registered.
        """
        try:
            return self._names[cls]
        except KeyError:
            raise RegistryError(f"class {cls!r} is not registered") from None


    def types(self) -> List[str]:
        return sorted(self._types)


def _register_core(registry: TypeRegistry) -> None:
    from .container import DirectoryExtraction, GroupExtraction
    from .data import BytesIoData, Data, DerivedData, FileData, FileMmapData, HttpCachedData, LazyFileData, SplicedData
    from .extraction import BytesExtraction, Extraction
    from .node import Node
    from .node_context import NodeContext
    from .reader import Cursor, Range, Reader

    for cls in (
        Data,
        FileData,
        FileMmapData,
        HttpCachedData,
        BytesIoData,
        Reader,
        Cursor,
        Range,
        Extraction,
        BytesExtraction,
        DirectoryExtraction,
        GroupExtraction,
        LazyFileData,
        DerivedData,
        SplicedData,
        Node,
        NodeContext,
    ):
        registry.register_type(cls, cls.__name__)


def build_registry(parser_modules: Iterable[str] = BUILTIN_PARSER_MODULES) -> TypeRegistry:
    """Build a registry with core types plus the given parser packages.

    Each parser package must expose ``register(registry)``.

    Args:
        parser_modules: Parser package names to import and register.

    Returns:
        A new ``TypeRegistry``.
    """
    import importlib

    registry = TypeRegistry()
    _register_core(registry)
    for module_name in parser_modules:
        # Note: module names here come from code (the allow-list), never from input.
        module = importlib.import_module(module_name)
        module.register(registry)
    return registry


_DEFAULT: Optional[TypeRegistry] = None


def default_registry() -> TypeRegistry:
    """Return the shared built-in registry (built on first use).

    Callers that want to extend or narrow it should ``.copy()`` it first.
    """
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = build_registry()
    return _DEFAULT
