"""Base ``Parser`` class for format-specific extraction parsers."""

from __future__ import annotations

import functools
from typing import Any, Callable, Dict, Optional, Type, TypeVar, Union

from .extraction import Extraction
from .node import UNLOADED_VALUE, Node
from .plain import check_options
from .reader import Range, Reader

F = TypeVar("F", bound=Callable[..., Any])


def parser_factory(module_name: str, format_version: int = 1) -> Callable[[F], F]:
    """Decorate a parser package's ``configure_pparser`` so the result remembers its options.

    The generated ``Parser`` class gets two class attributes:

    - ``_pparse_module``: ``module_name`` (the registry key of the package).
    - ``_pparse_options``: the keyword arguments ``configure_pparser`` was called with.

    Options are validated as plain values (rule R1) so they can be serialized
    and passed back to ``configure_pparser`` to rebuild an equivalent parser.

    Args:
        module_name: The parser package name, e.g. ``"thirdparty.pparse.lazy.zip"``.
        format_version: Version of the parser's saved state (context and state
            fields). Bump it when those change incompatibly; XML import rejects
            documents written by a newer version.

    Returns:
        A decorator for ``configure_pparser``.
    """


    def deco(fn: F) -> F:


        @functools.wraps(fn)
        def wrapper(**kwargs: Any) -> Any:
            check_options(kwargs)
            cls = fn(**kwargs)
            cls._pparse_module = module_name
            cls._pparse_options = dict(kwargs)
            cls._pparse_format_version = format_version
            return cls

        wrapper._pparse_module = module_name  # type: ignore[attr-defined]
        wrapper._pparse_format_version = format_version  # type: ignore[attr-defined]
        return wrapper  # type: ignore[return-value]

    return deco


"""
    Parser Considerations:

    It is the parser's responsibility to be lazy. The framework will allow a parser to
    attempt to scan over the data within its scope. The parser can choose to do all of
    the parsing in this phase, or remain willfully ignorant of the data until the user
    references the data.

    It is difficult to anticipate the types of references that all interfaces would
    require. Therefore its also the parser's responsibility to implement the lookup
    API for the data within its scope. Parsers must use the framework's children member
    to advertise data that it is not willing or able to parse (e.g. another file within
    a zip container).

    It may be possible to implement an 80% solution API for referencing data in a generic
    way. The idea is that all data should be representable in a graph and you'd string
    together references to create a generic path to access any given information in the
    graph. In the generic data graph we'd have nodes that have children nodes and attributes.
    An API might resemble:

    - Node.parents() -> [Node] -> Return array of parents (strong refs).
    - Node.children() -> [weakref(Node)] -> Return array of childen (weak refs).
    - Triggers parse/load
    - Node.attributes() -> {} - Return dictionary of attributes.
    - Triggers parse/load
    - Node.child(index=-1) -> Node - Return strong ref child.
    - Triggers parse/load
    - Node.as_{bytes,i64,u64,str}() - Cast raw data as type.
    - Triggers parse/load
    - Node.loaded() - Is the data loaded and parsed?
    - Node.range() - A range of data this node covers.
    - Note: There could be situations where a conceptual "Node" is a non-continguous
            set of ranges in the data. Joining non-continguous sections of data into
            a cohesive object is not the responsibility of the parser or framework.
            That responsibility should fall to a higher level framework or code base.
    - Note: There should be nothing preventing nodes from overlapping. Its is the parsers
            responsibility to manage that situation and be aware that readahead
            optimizations will break when moving backward in memory.

    If all the child references were weakref. As long as there is a strong reference to
    the child, its path will remain.

    All nodes should be either in a loaded state or unloaded state. In the loaded state
    they are fully cached and dereference-able. In the unloaded state, the node is only
    a cursor into the data to be parsed.

    Note: When processing a large JSON object or array, all of the data needs to be
    read and parsed to know where the end of the object is and all of its immediate
    children.

    When scanning a file or Artifact, parse entire file to tracking size of:
    - What are the sizes of strings and serialized arrays of primatives?
    - What is the memory footprint of the data structure up to leaf nodes?
"""


# Base Parser for Extraction parsers.
class Parser:
    """Abstract base class for format-specific parsers attached to an ``Extraction``.

    A ``Parser`` is responsible for lazily interpreting the bytes provided by
    its ``Extraction`` and populating a tree of ``Node`` objects.  Concrete
    subclasses override ``match_extension`` and ``match_magic`` so the framework
    can auto-detect the right parser for a given data source.

    If ``base_state_cls`` is provided the constructor automatically discovers
    all transitive subclasses and registers them by name in ``_all_states``,
    enabling state lookup by string name via ``_init_state_as_cls``. (Required for
    XML load and resume.)

    Args:
        source: The ``Extraction`` this parser will consume.
        id: A unique string identifier for this parser within the extraction.
        base_state_cls: Optional base class for the parser's state machine.
            All subclasses of this class are registered in ``_all_states``.

    Raises:
        TypeError: If ``source`` is not an ``Extraction`` instance.
    """


    def __init__(self, source: Extraction, id: str, base_state_cls: Optional[Type[Any]] = None) -> None:
        if not isinstance(source, Extraction):
            raise TypeError("source must be an Extraction")

        # parser id
        # TODO: Shouldn't this be self known?
        self._id: str = id

        # parent source
        self._source = source

        # _all_states allows us to get a state class via a string name (in the context of a parser name)
        self._all_states = {}
        self._base_state_cls = None
        if base_state_cls:
            self._base_state_cls = base_state_cls


            def all_subclasses(base_cls):
                return base_cls.__subclasses__() + [s for sub in base_cls.__subclasses__() for s in all_subclasses(sub)]

            state_classes = all_subclasses(base_state_cls)
            for state in state_classes:
                self._all_states[state.__name__] = state

        # Make the parser reachable from its extraction.
        source.add_parser(id, self)

    # Set by @parser_factory on the generated class.
    _pparse_module: Optional[str] = None
    _pparse_options: Dict[str, Any] = {}


    def id(self) -> str:
        """Return this parser's identifier within its extraction."""
        return self._id


    def module(self) -> str:
        """Return the registry name of this parser's package.

        Returns:
            The ``@parser_factory`` module name, falling back to the class's module.
        """
        return self._pparse_module or type(self).__module__


    def members(self) -> Dict[str, Any]:
        """Return ``{role: extraction}`` handed to this parser as a group's companions.

        Non-empty when the parser runs on a ``GroupExtraction`` (a scanner group):
        group parsers use these instead of opening companion files themselves.
        """
        members = getattr(self._source, "members", None)
        return dict(members()) if callable(members) else {}


    def options(self) -> Dict[str, Any]:
        """Return the ``configure_pparser`` keyword arguments that built this parser's class.

        ``registry.parser(p.module())(**p.options())`` rebuilds an equivalent class.

        Returns:
            A copy of the options mapping.
        """
        return dict(self._pparse_options)


    def make_root_node(self, parent: Optional[Any] = None, **kwargs: Any) -> Any:
        """Create the root ``Node`` of this parser's result tree.

        Raises:
            NotImplementedError: Must be implemented by each concrete parser.
        """
        raise NotImplementedError()

    # Context class for nodes created with new_node() (None: the base NodeContext).
    CONTEXT_CLASS: Optional[Type[Any]] = None


    def new_node(
        self,
        parent: Optional[Node],
        *,
        value: Any = UNLOADED_VALUE,
        state: Optional[Union[str, Type[Any]]] = None,
        ctx_class: Optional[Type[Any]] = None,
        reader: Optional[Reader] = None,
        length: Optional[int] = None,
        queue: bool = False,
        required: bool = False,
        node_class: Optional[Type[Node]] = None,
        **ctx_fields: Any,
    ) -> Node:
        """Create a child node (the one way to make nodes inside a parser).

        Args:
            parent: The parent node (``None`` for a root; then ``reader`` is required).
            value: Initial value: ``UNLOADED_VALUE`` (default), or an empty
                container (``{}``/``[]``) the states fill in.
            state: Initial state class (or its name); validated against this
                parser's states.
            ctx_class: Context class (default: ``self.CONTEXT_CLASS``, else ``NodeContext``).
            reader: Where the node starts (default: the parent context's current position).
            length: If given, the node's reader is limited to ``length`` bytes.
            queue: Append the node to the parent's descendants, so ``Node.load``
                loads it after the parent's current state returns.
            required: With ``queue``: the parent cannot go on until this node is
                complete, so ``Node.load`` loads it whatever a ``RecursionControl``
                says (see ``NodeContext.queue``).
            node_class: ``Node`` subclass to instantiate.
            **ctx_fields: Context attributes to set; each must be a declared
                ``XML_FIELDS`` name of the context class.

        Returns:
            The new node.

        Raises:
            TypeError: If a ``ctx_fields`` name is not declared by the context class.
            ValueError: If ``required`` is given without ``queue``.
        """
        if required and not queue:
            raise ValueError("new_node(required=True) needs queue=True")
        if reader is None:
            if parent is None:
                raise ValueError("new_node() needs a parent or a reader")
            reader = parent.ctx().reader()
        if length is not None:
            reader = Range(reader, length)

        node = (node_class or Node)(
            reader, self, default_value=value, parent=parent, ctx_class=ctx_class or self.CONTEXT_CLASS
        )
        ctx = node.ctx()
        if ctx_fields:
            declared = ctx.xml_field_names()
            undeclared = sorted(set(ctx_fields) - set(declared))
            if undeclared:
                raise TypeError(f"{type(ctx).__name__} does not declare field(s) {undeclared} in XML_FIELDS")
            for name, field_value in ctx_fields.items():
                setattr(ctx, name, field_value)
        if state is not None:
            ctx._next_state(self._init_state_as_cls(state))
        if queue:
            if parent is None:
                raise ValueError("new_node(queue=True) needs a parent")
            parent.ctx().queue(node, required=required)
        return node


    def new_result_root(self, parent: Optional[Any] = None, **kwargs: Any) -> Any:
        """Create the root node and register it as this parser's result in its extraction.

        Nested parsers should use this instead of ``make_root_node`` so the
        root is reachable both from ``parent``'s value and from the child
        extraction's results.

        Args:
            parent: The parent ``Node`` in the enclosing parser's tree, if any.
            **kwargs: Forwarded to ``make_root_node``.

        Returns:
            The new root ``Node``.
        """
        root = self.make_root_node(parent=parent, **kwargs)
        self._source.add_result(self._id, root)
        return root


    def _init_state_as_cls(self, init_state: Union[str, Type[Any]]) -> Type[Any]:
        """Resolve ``init_state`` to a state class, validating it in the process.

        Accepts either a string name (looked up in ``_all_states``) or an
        actual class object (validated as a subclass of ``_base_state_cls``).
        (Required for XML load and resume.)

        Args:
            init_state: A state class or the string name of a registered state.

        Returns:
            The resolved state class.

        Raises:
            Exception: If a string name is not registered, if the argument is
                not a class object, or if the class is not a subclass of
                ``_base_state_cls``.
        """
        if isinstance(init_state, str):
            if init_state not in self._all_states:
                raise Exception(
                    f"{self._base_state_cls.__name__} subclass given as string ({init_state}) is not in scope."
                )
            return self._all_states[init_state]

        if self._base_state_cls:
            if not isinstance(init_state, type):
                raise Exception("init_state parameter is not a class object.")
            if not issubclass(init_state, self._base_state_cls):
                raise Exception(
                    f"Given state class ({init_state.__name__}) not a subclass of {self._base_state_cls.__name__}"
                )

        return init_state


    def derive(
        self,
        node: Any = None,
        codec: str = "",
        input: Any = None,
        length: Optional[int] = None,
        name: Optional[str] = None,
    ) -> Extraction:
        """Link a compressed field's decoded bytes as a child extraction of this parser's source.

        ``input`` defaults to ``node``'s range; see ``lib.derive.derive_field`` for the
        other forms (pieces, a growing ``SplicedData``). Limits (transform depth,
        compression ratio, repeats) apply when the child is decoded.
        """
        from .derive import derive_field

        if input is None:
            if node is None or not node.has_length():
                raise ValueError("derive needs an input range (or a node with a known length)")
            from .reader import Range

            input = Range(node._reader.dup(), node.length())
        return derive_field(self.source(), codec, input, length, name)


    def source(self) -> Extraction:
        """Return the ``Extraction`` this parser is consuming.

        Returns:
            The parent ``Extraction`` instance.
        """
        return self._source


    @staticmethod
    def match_extension(fname: str) -> bool:
        """Return whether the given filename suggests this parser can handle the data.

        Args:
            fname: The filename or path to test.

        Returns:
            ``True`` if the extension matches, ``False`` otherwise.
            The base implementation always returns ``False``.
        """
        return False


    @staticmethod
    def match_magic(cursor: Any) -> bool:
        """Return whether the magic bytes at the start of the data match this format.

        Args:
            cursor: A ``Reader`` positioned at the beginning of the data.

        Returns:
            ``True`` if the magic bytes match, ``False`` otherwise.
            The base implementation always returns ``False``.
        """
        return False
