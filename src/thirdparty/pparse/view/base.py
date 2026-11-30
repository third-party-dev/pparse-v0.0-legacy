"""Base class for views: the parse-a-file boilerplate shared by every format.

A view opens a data source, runs one parser over it and exposes the result
(plus format-specific helpers, e.g. tensor accessors). Subclasses declare:

- ``PARSER_MODULE``: registry name of the parser package
  (``"thirdparty.pparse.lazy.json"``).
- ``RESULT_KEY``: parser id / result key (``"json"``).
- ``DEFAULT_NAME``: extraction name used for in-memory buffers.
- ``PARSER_OPTIONS``: ``configure_pparser`` options; override
  ``parser_options(fname)`` when they depend on the file or on call arguments.

and may override ``_after_load()`` for post-processing (runs under the same
error handling as the parse).

Errors: parsing errors are recorded in ``errors`` instead of being printed.
``EndOfDataException`` is expected for partial files and never raised. With
``tolerant=True`` (the default) other errors are recorded too and the view stays
usable; with ``tolerant=False`` they are re-raised. ``print_errors()`` reports
them the way the CLIs always have.
"""

from __future__ import annotations

import logging
import sys
import traceback
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse

log = logging.getLogger(__name__)


class View:
    """Shared open/parse/result logic for format views."""

    PARSER_MODULE: str = ""
    RESULT_KEY: str = ""
    DEFAULT_NAME: str = "unnamed"
    PARSER_OPTIONS: Dict[str, Any] = {}


    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        self._extraction = extraction
        self.tolerant = tolerant
        self.errors: List[BaseException] = []


    # ----- hooks -----
    def parser_options(self, fname: str) -> Dict[str, Any]:
        """Return the ``configure_pparser`` options for parsing ``fname``."""
        return dict(self.PARSER_OPTIONS)


    def _after_load(self) -> None:
        """Post-process the loaded result (format-specific indexes, tensor tables, ...)."""


    # ----- opening -----
    def from_data(
        self, data: Any, fname: Optional[str] = None, recursion: Optional[pparse.RecursionControl] = None
    ) -> Any:
        """Parse ``data`` (a ``pparse.Data``) and return ``self``."""
        fname = fname or self.DEFAULT_NAME
        self.errors = []
        self._extraction = pparse.BytesExtraction(name=fname, reader=pparse.Range(data.open(), data.length))
        try:
            factory = pparse.default_registry().parser(self.PARSER_MODULE)
            parser = factory(**self.parser_options(fname))(self._extraction, self.RESULT_KEY)
            parser.new_result_root().load(recursion=recursion)
            self._after_load()
        except pparse.EndOfDataException as e:
            self._record(e)
        except Exception as e:
            self._record(e)
            if not self.tolerant:
                raise
        return self


    def open_fpath(self, fpath: str, recursion: Optional[pparse.RecursionControl] = None) -> Any:
        """Parse the file at ``fpath``."""
        return self.from_data(pparse.FileData(path=fpath), fname=fpath, recursion=recursion)


    def open_url(self, url: str, recursion: Optional[pparse.RecursionControl] = None, session: Any = None) -> Any:
        """Parse a remote resource over HTTP (ranged requests, chunk cache)."""
        return self.from_data(pparse.HttpCachedData(url=url, session=session), fname=url, recursion=recursion)


    def from_bytesio(
        self, bytes_io: Any, fname: Optional[str] = None, recursion: Optional[pparse.RecursionControl] = None
    ) -> Any:
        """Parse an in-memory ``io.BytesIO`` buffer."""
        return self.from_data(pparse.BytesIoData(bytes_io=bytes_io), fname=fname, recursion=recursion)


    # ----- results and errors -----
    def root_node(self) -> pparse.Node:
        """Return the root node of the parse result."""
        return self._extraction._result[self.RESULT_KEY]


    @property
    def complete(self) -> bool:
        """Whether the last parse finished without errors."""
        return not self.errors


    def _record(self, error: BaseException) -> None:
        self.errors.append(error)
        log.info("%s parse of %s stopped: %s", self.RESULT_KEY, self._extraction and self._extraction.name(), error)


    def print_errors(self, file: Any = None) -> None:
        """Print recorded errors: the message, plus a traceback (stderr) for unexpected ones."""
        for error in self.errors:
            print(error, file=file or sys.stdout)
            if not isinstance(error, pparse.EndOfDataException):
                traceback.print_exception(type(error), error, error.__traceback__)
