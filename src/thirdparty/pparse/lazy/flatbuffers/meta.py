from __future__ import annotations

from typing import Any

from thirdparty.pparse.lib import unexpected


class FlatbuffersSchema:


    def __init__(self, schema_obj: dict[str, Any] = {}) -> None:
        # TODO: Consider default should have all references below (but empty)?
        self._schema: dict[str, Any] = schema_obj

        self.root_table_name: str = self._schema['root_table']['name']

        # self.enums = {e['name']: e for e in self._schema.get('enums', [])}
        self.enums: list[Any] = self._schema.get('enums', [])
        self.objects: dict[str, Any] = {o['name']: o for o in self._schema.get('objects', [])}

        self.objects_by_index: dict[int, Any] = {}
        for idx, obj in enumerate(self._schema.get('objects', [])):
            self.objects_by_index[idx] = obj

        self.enums_by_index: dict[int, Any] = {}
        for idx, enum in enumerate(self._schema.get('enums', [])):
            self.enums_by_index[idx] = enum

        # Schema refs (Plan 1 §6.2): descriptors are plain dicts from the schema JSON,
        # so they are named by position and looked up by identity.
        self._ref_by_id: dict[int, str] = {}
        self._desc_by_ref: dict[str, Any] = {}
        for oidx, obj in enumerate(self._schema.get('objects', [])):
            self._add_ref(f"obj:{oidx}", obj)
            for fidx, field in enumerate(obj.get('fields', [])):
                self._add_ref(f"obj:{oidx}/field:{fidx}", field)
        for eidx, enum in enumerate(self._schema.get('enums', [])):
            self._add_ref(f"enum:{eidx}", enum)
            for vidx, value in enumerate(enum.get('values', [])):
                self._add_ref(f"enum:{eidx}/value:{vidx}", value)

        # Type format strings for struct.unpack - using base_type string names
        self.TYPE_FORMATS: dict[str, str] = {
            'Bool': '<?',
            'Byte': '<b',
            'UByte': '<B',
            'Short': '<h',
            'UShort': '<H',
            'Int': '<i',
            'UInt': '<I',
            'Long': '<q',
            'ULong': '<Q',
            'Float': '<f',
            'Double': '<d',
        }

        # Type sizes in bytes
        self.TYPE_SIZES: dict[str, int] = {
            'Bool': 1,
            'Byte': 1,
            'UByte': 1,
            'Short': 2,
            'UShort': 2,
            'Int': 4,
            'UInt': 4,
            'Long': 8,
            'ULong': 8,
            'Float': 4,
            'Double': 8,
        }


    @staticmethod
    def union_member(enum: dict[str, Any], utype: int) -> Any:
        """Object member of a union enum whose *value* is ``utype``; ``None`` for ``NONE`` or an unknown value.

        Schema enums may have holes, so the position in ``values`` is not the value.

        Raises:
            UnsupportedFormatException: The member is not a table (not supported yet).
        """
        for value in enum.get('values', []):
            if int(value.get('value', 0)) == utype:
                base = value.get('union_type', {}).get('base_type', 'None').lower()
                if base == 'none':
                    return None
                if base != 'obj':
                    unexpected(f"flatbuffers union of {value['union_type']['base_type']!r} is not supported yet")
                return value
        return None


    def _add_ref(self, ref: str, desc: Any) -> None:
        self._ref_by_id[id(desc)] = ref
        self._desc_by_ref[ref] = desc


    def ref(self, desc: Any) -> str:
        """Return the stable name of a schema descriptor.

        Forms: ``obj:<i>``, ``obj:<i>/field:<j>``, ``enum:<i>``, ``enum:<i>/value:<j>``
        (indices into the schema's ``objects``/``fields``/``enums``/``values`` lists).

        Raises:
            TypeError: If ``desc`` is not a descriptor of this schema.
        """
        try:
            return self._ref_by_id[id(desc)]
        except KeyError:
            raise TypeError(f"not a descriptor of this flatbuffers schema: {desc!r:.80}") from None


    def resolve(self, ref: str) -> Any:
        """Inverse of ``ref``.

        Raises:
            KeyError: If ``ref`` does not name a descriptor of this schema.
        """
        return self._desc_by_ref[ref]
