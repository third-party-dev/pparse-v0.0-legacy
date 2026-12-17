#!/usr/bin/env python3
"""Public API for the pparse framework.

Exports all symbols so callers can import everything they need from ``thirdparty.pparse.lib``.
"""

import logging

log = logging.getLogger(__name__)


from .constants import (
    AGAIN,
    ASCEND,
    NEXT,
    INLINE_BUFFER_MAX,
)

__all__ = [
    'AGAIN',
    'ASCEND',
    'NEXT',
    'INLINE_BUFFER_MAX',
]


from .exceptions import (
    EndOfDataException,
    EndOfNodeException,
    UnsupportedFormatException,
    BufferFullException,
    unexpected,
    set_debug,
    debug_enabled,
    NestedLoadError,
    set_strict_loads,
    strict_loads_enabled,
)

__all__ += [
    'EndOfDataException',
    'EndOfNodeException',
    'UnsupportedFormatException',
    'BufferFullException',
    'unexpected',
    'set_debug',
    'debug_enabled',
    'NestedLoadError',
    'set_strict_loads',
    'strict_loads_enabled',
]


from .node_context import NodeContext

__all__ += ['NodeContext']


from .state import State, CompleteState

__all__ += ['State', 'CompleteState']


from .node import (
    UNLOADED_VALUE,
    RecursionControl,
    Node,
)

__all__ += [
    'UNLOADED_VALUE',
    'RecursionControl',
    'Node',
]


from .reader import (
    Reader,
    Cursor,
    Range,
)

__all__ += [
    'Reader',
    'Cursor',
    'Range',
]


from .data import (
    Data,
    HttpCachedData,
    # HttpRangeData,  # Not recommended.
    FileData,
    FileMmapData,  # Untested.
    BytesIoData,
)

__all__ += [
    'Data',
    'HttpCachedData',
    'FileData',
    'FileMmapData',  # Untested.
    'BytesIoData',
]


from .checkpoints import (
    Checkpoint,
    CheckpointIndex,
    CheckpointPolicy,
    default_policy as default_checkpoint_policy,
    set_default_policy as set_default_checkpoint_policy,
)

__all__ += [
    'Checkpoint',
    'CheckpointIndex',
    'CheckpointPolicy',
    'default_checkpoint_policy',
    'set_default_checkpoint_policy',
]


from .extraction import (
    Extraction,
    BytesExtraction,
)

__all__ += [
    'Extraction',
    'BytesExtraction',
]


from .provenance import (
    Provenance,
    Root,
    Slice,
    Derived,
    Spliced,
    File,
)

__all__ += [
    'Provenance',
    'Root',
    'Slice',
    'Derived',
    'Spliced',
    'File',
]


from .parser import Parser, parser_factory

__all__ += ['Parser', 'parser_factory']


from .data import LazyFileData

__all__ += ['LazyFileData']


from .provenance import DirectoryProvenance, Group

__all__ += ['DirectoryProvenance', 'Group']


from . import memory
from .memory import MemoryBudgetExceeded, MemoryHook, use_memory_hook

__all__ += ['memory', 'MemoryBudgetExceeded', 'MemoryHook', 'use_memory_hook']


from . import identify
from .identify import (
    PROBE_HEAD,
    PROBE_TAIL,
    Claim,
    Listing,
    ListingEntry,
    LoadPolicy,
    Match,
    ParserInfo,
    ProbeInput,
    Rank,
    best_matches,
)

__all__ += [
    'identify',
    'PROBE_HEAD',
    'PROBE_TAIL',
    'Claim',
    'Listing',
    'ListingEntry',
    'LoadPolicy',
    'Match',
    'ParserInfo',
    'ProbeInput',
    'Rank',
    'best_matches',
]


from . import container
from .container import Container, DirectoryContainer, DirectoryExtraction, EntryDesc, GroupExtraction, ScopedContainer

__all__ += ['container', 'Container', 'DirectoryContainer', 'DirectoryExtraction', 'EntryDesc', 'GroupExtraction', 'ScopedContainer']


from . import provenance

__all__ += ['provenance']


from .registry import TypeRegistry, RegistryError, default_registry

__all__ += ['TypeRegistry', 'RegistryError', 'default_registry']


from .tensor import Tensor

__all__ += ['Tensor']


from .data import DerivedData, SplicedData

__all__ += ['DerivedData', 'SplicedData']


from .xmlio import (
    ExportOptions,
    ImportOptions,
    XmlError,
    XmlExportError,
    XmlImportError,
    XmlVerifyError,
    XmlSecurityError,
    XML_INDENT_MAX,
    save_xml,
    save_xml_string,
    load_xml,
    load_xml_with_ids,
)

__all__ += [
    'ExportOptions',
    'ImportOptions',
    'XmlError',
    'XmlExportError',
    'XmlImportError',
    'XmlVerifyError',
    'XmlSecurityError',
    'XML_INDENT_MAX',
    'save_xml',
    'save_xml_string',
    'load_xml',
    'load_xml_with_ids',
]


from .pparsexml import PparseXml

__all__ += ['PparseXml']


from .locator import Locator, Step, locate

__all__ += ['Locator', 'Step', 'locate']

from .derive import derive_field, sniff_codec

__all__ += ['derive_field', 'sniff_codec']
