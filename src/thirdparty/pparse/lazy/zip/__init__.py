from __future__ import annotations

import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zip.meta import Zip
from thirdparty.pparse.lazy.zip.state import ZipParsingMagic

from thirdparty.pparse.lazy.zip.state import ZipParsingState


@pparse.parser_factory("thirdparty.pparse.lazy.zip")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            if not fname:
                return False
            for ext in [".zip"]:
                if fname.endswith(ext):
                    return True
            return False


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            if cursor.peek(len(Zip.SIGNATURE)) == Zip.SIGNATURE:
                return True
            return False


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[ZipParsingState] = ZipParsingMagic
        ) -> pparse.Node:

            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(self._source.open(), self, default_value=[], parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "zip") -> None:
            super().__init__(source, id, ZipParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.zip") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            extraction = pparse.BytesExtraction.for_reader(name, reader, parent=parent)
            return Parser(extraction)


        def entry_provenance(self, entry_node: pparse.Node) -> pparse.Derived:
            """Return ``Derived`` provenance describing how to rebuild an entry's decompressed bytes.

            Args:
                entry_node: A zip entry node (a map with ``compression``, ``crc32`` and
                    a ``decomp_data`` node covering the entry's compressed bytes).

            Returns:
                ``Derived`` provenance relative to this parser's extraction.

            Raises:
                pparse.UnsupportedFormatException: If the entry's compression has no recipe.
            """
            meta = entry_node._value
            decomp = meta['decomp_data']
            if meta['compression'] == 8:
                recipe = pparse.provenance.RECIPE_ZIP_INFLATE
            elif meta['compression'] == 0:
                recipe = pparse.provenance.RECIPE_ZIP_STORED
            else:
                raise pparse.UnsupportedFormatException(f"No recipe for zip compression {meta['compression']}")

            # With a data descriptor the local header crc32 can be 0; prefer the descriptor.
            crc32 = meta.get('crc32') or (meta.get('zip_desc') or {}).get('crc32') or None
            length = decomp.length() if decomp.has_length() else meta.get('comp_size')
            return pparse.Derived(self._source, recipe, decomp.tell(), length, crc32)


        def new_map_node(self, parent: pparse.Node) -> pparse.Node:
            return pparse.Node(parent.ctx().reader(), self, default_value={}, parent=parent)


        def new_data_node(self, parent: pparse.Node) -> pparse.Node:
            return pparse.Node(parent.ctx().reader(), self, parent=parent)


        def _end_container_node(self, node: pparse.Node) -> None:
            ctx = node.ctx()
            parent = ctx.parent()
            if parent:
                log.debug(f"end_container (off:{ctx.tell()}): Backtracking to parent.")

                # Set the end pointer to advance parent past field.
                ctx.mark_end(node)

                # Fast forward past the bit we just parsed.
                parent.ctx().seek(ctx._end)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    """Register the zip parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.zip", configure_pparser)
    registry.register_type(ZipParsingState)
