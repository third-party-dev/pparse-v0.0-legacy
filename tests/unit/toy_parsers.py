"""Test-only claim parsers for scanner group tests.

- ``toy.xmlbin``: ``<name>.xml`` whose root is ``<net`` plus ``<name>.bin`` (OpenVINO-like).
- ``toy.repo``: ``config.json`` plus every other group in the directory (a group of groups).
- ``toy.greedy``: weakly claims any ``.bin`` as its own group (loses conflicts to xmlbin).
"""

from __future__ import annotations

from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import Claim, Listing, ParserInfo, Rank


class ToyState(pparse.State):
    """Base class of toy states."""


class ToyComplete(ToyState, pparse.CompleteState):
    """Terminal state."""


class ToyRead(ToyState):
    """Read the anchor and record each member's size (and nested group results)."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        node._value["anchor"] = ctx.read_exact(ctx.left(), "toy anchor").decode("utf-8", "replace")
        members = {}
        for role, member in parser.members().items():
            results = member.results()
            if results:
                members[role] = {"results": sorted(results)}
            else:
                members[role] = {"size": member.data().length}
        node._value["members"] = members
        ctx._next_state(ToyComplete)
        return pparse.ASCEND


def _factory(module: str) -> Any:
    @pparse.parser_factory(module)
    def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
        class Parser(pparse.Parser):
            def __init__(self, source: pparse.Extraction, id: str = module.rsplit(".", 1)[-1]) -> None:
                super().__init__(source, id, ToyState)

            def make_root_node(self, parent: Optional[pparse.Node] = None, **_: Any) -> pparse.Node:
                return self.new_node(parent, value={}, state=ToyRead, reader=self._source.open())

        return Parser

    return configure_pparser


def claim_xmlbin(listing: Listing) -> Iterator[Claim]:
    for entry in listing.entries:
        if entry.is_group or not entry.name.endswith(".xml"):
            continue
        sample = listing.sample(entry.path)
        if sample is None or b"<net" not in sample.head:
            continue
        weights = listing.get(entry.name[: -len(".xml")] + ".bin")
        if weights is not None:
            yield Claim("toy.xmlbin", entry.path, {"weights": weights.path}, frozenset({"weights"}))


def claim_repo(listing: Listing) -> Iterator[Claim]:
    config = listing.get("config.json")
    groups = {
        e.group_parser.rsplit(".", 1)[-1]: e.path
        for e in listing.entries
        if e.is_group and e.group_parser != "toy.repo"
    }
    if config is not None and groups:
        yield Claim("toy.repo", config.path, groups, frozenset(groups))


def claim_greedy(listing: Listing) -> Iterator[Claim]:
    for entry in listing.entries:
        if not entry.is_group and entry.name.endswith(".bin"):
            yield Claim("toy.greedy", entry.path, {}, frozenset(), rank=Rank.EXTENSION)


def register(registry: pparse.TypeRegistry, greedy: bool = False) -> None:
    for module, fn in (("toy.xmlbin", claim_xmlbin), ("toy.repo", claim_repo)) + (
        (("toy.greedy", claim_greedy),) if greedy else ()
    ):
        registry.register_parser(
            module, _factory(module), ParserInfo(module, claim=fn, default_load=pparse.LoadPolicy("full"))
        )
    registry.register_type(ToyState)
