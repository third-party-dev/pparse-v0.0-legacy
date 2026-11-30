"""Compatibility shim: ``PparseXml`` now wraps ``thirdparty.pparse.lib.xmlio``.

The original stub (``PparseXml``/``ResultRef``/``ContextRef``) read a draft
document format that never had an exporter. Documents are now written by
``save_xml`` and read by ``load_xml``; ``PparseXml.from_xml`` is kept for
existing callers and reads the same (new) format.
"""

from __future__ import annotations

from typing import Any

from .extraction import Extraction


class PparseXml:
    """Result of importing a pparse XML document.

    Attributes:
        extraction: The root ``Extraction`` of the imported tree.
    """


    def __init__(self, extraction: Extraction) -> None:
        self.extraction = extraction


    @classmethod
    def from_xml(cls, xml_src: Any, **options: Any) -> PparseXml:
        """Import a document (path, file object, ``bytes`` or XML ``str``) with ``load_xml``.

        Args:
            xml_src: The document. A ``str`` starting with ``<`` is treated as XML text.
            **options: ``ImportOptions`` fields.
        """
        from .xmlio import load_xml

        if isinstance(xml_src, str) and xml_src.lstrip().startswith("<"):
            xml_src = xml_src.encode("utf-8")
        return cls(load_xml(xml_src, **options))
