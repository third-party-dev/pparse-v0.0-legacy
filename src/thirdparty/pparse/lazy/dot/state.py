"""DOT states: the header, then one statement part per step, with subgraph scopes kept in the value."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional, Tuple

import thirdparty.pparse.lib as pparse

from .lex import Need, Tokens

MAX_WINDOW = 4 << 20
MAX_ITEMS = 1 << 20
MAX_DEPTH = 256
WORKING = ("stack", "chain", "statement", "index", "edge_index")


class DotState(pparse.State):
    """Base class of DOT parser states."""


class Complete(DotState, pparse.CompleteState):
    """Terminal state."""


def unit(ctx: Any, parse: Callable[[Tokens], Any]) -> Any:
    """Run ``parse`` over a growing window; consume what it used only when it succeeds."""
    window = 256
    while True:
        data = bytes(ctx.peek(window))
        tokens = Tokens(data)
        try:
            result = parse(tokens)
        except Need:
            if len(data) < window:
                raise ctx.not_enough(len(data) + 1, len(data), "DOT statement")
            if window >= MAX_WINDOW:
                raise pparse.UnsupportedFormatException("DOT statement exceeds the parser's byte limit")
            window *= 4
            continue
        ctx.skip(tokens.at)
        return result


def attribute_lists(tokens: Tokens) -> Dict[str, str]:
    found: Dict[str, str] = {}
    while tokens.punct("["):
        while not tokens.punct("]"):
            name = tokens.identifier()
            found[name] = tokens.identifier() if tokens.punct("=") else ""
            tokens.punct(",", ";")
    return found


def node_id(tokens: Tokens) -> Tuple[str, str]:
    name = tokens.identifier()
    port = []
    while len(port) < 2 and tokens.punct(":"):
        port.append(tokens.identifier())
    return name, ":".join(port)


def subgraph_start(tokens: Tokens) -> Tuple[bool, Optional[str]]:
    """``(True, name)`` if a subgraph opens here."""
    if tokens.punct("{"):
        return True, None
    if tokens.keyword() == "subgraph":
        tokens.take()
        name = None if tokens.peek() == ("punct", "{") else tokens.identifier()
        tokens.expect("{")
        return True, name
    return False, None


class Header(DotState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()

        def parse(tokens: Tokens) -> tuple:
            strict = tokens.keyword() == "strict"
            if strict:
                tokens.take()
            kind = tokens.keyword()
            if kind not in ("graph", "digraph"):
                raise pparse.UnsupportedFormatException("not a DOT graph")
            tokens.take()
            name = None if tokens.peek() == ("punct", "{") else tokens.identifier()
            tokens.expect("{")
            return strict, kind == "digraph", name

        if not node._value and bytes(ctx.peek(3)) == b"\xef\xbb\xbf":
            ctx.skip(3)
        strict, directed, name = unit(ctx, parse)
        node._value.update(
            strict=strict, directed=directed, name=name, attributes={}, nodes=[], edges=[], subgraphs=[], regions=[],
            stack=[dict(members={}, node={}, edge={}, subgraph=None, chain=[])], chain=[], statement=False,
            index={}, edge_index={},
        )
        ctx._next_state(Body)
        return pparse.AGAIN


def mention(value: Dict[str, Any], name: str) -> None:
    scope = value["stack"][-1]
    if name not in value["index"]:
        if len(value["nodes"]) >= MAX_ITEMS:
            raise pparse.UnsupportedFormatException("too many DOT nodes")
        value["index"][name] = len(value["nodes"])
        value["nodes"].append(dict(id=name, attributes=dict(scope["node"])))
    scope["members"][name] = True


def open_scope(value: Dict[str, Any], name: Optional[str]) -> None:
    parent = value["stack"][-1]
    if len(value["stack"]) > MAX_DEPTH or len(value["subgraphs"]) >= MAX_ITEMS:
        raise pparse.UnsupportedFormatException("too many or too deep DOT subgraphs")
    value["subgraphs"].append(dict(name=name, parent=parent["subgraph"], attributes={}, nodes=[]))
    value["stack"].append(
        dict(members={}, node=dict(parent["node"]), edge=dict(parent["edge"]),
             subgraph=len(value["subgraphs"]) - 1, chain=value["chain"])
    )
    value["chain"] = []


def finish(value: Dict[str, Any], attributes: Dict[str, str]) -> None:
    """The statement ended: apply its attributes to the node, or emit the chain's edges."""
    chain = value["chain"]
    if value["statement"] and len(chain) == 1:
        value["nodes"][value["index"][chain[0][0][0]]]["attributes"].update(attributes)
    combined = dict(value["stack"][-1]["edge"], **attributes)
    for tails, heads in zip(chain, chain[1:]):
        if len(tails) * len(heads) + len(value["edges"]) > MAX_ITEMS:
            raise pparse.UnsupportedFormatException("too many DOT edges")
        for tail, tail_port in tails:
            for head, head_port in heads:
                if value["strict"]:
                    ends = [tail, head] if value["directed"] else sorted([tail, head])
                    key = json.dumps(ends)
                    if key in value["edge_index"]:
                        value["edges"][value["edge_index"][key]]["attributes"].update(attributes)
                        continue
                    value["edge_index"][key] = len(value["edges"])
                value["edges"].append(
                    dict(source=tail, target=head, source_port=tail_port, target_port=head_port,
                         attributes=dict(combined))
                )
    value.update(chain=[], statement=False)


class Body(DotState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        if value["chain"]:
            return self._tail(ctx, value)

        def parse(tokens: Tokens) -> tuple:
            if tokens.punct(";", ","):
                return ("none",)
            if tokens.punct("}"):
                return ("close",)
            opened, name = subgraph_start(tokens)
            if opened:
                return "open", name
            word = tokens.keyword()
            if word in ("graph", "node", "edge"):
                tokens.take()
                return "defaults", word, attribute_lists(tokens)
            first = tokens.identifier()
            if tokens.punct("="):
                return "attribute", first, tokens.identifier()
            port = []
            while len(port) < 2 and tokens.punct(":"):
                port.append(tokens.identifier())
            return "node", first, ":".join(port)

        kind, *rest = unit(ctx, parse)
        scope = value["stack"][-1]
        attributes = value["attributes"] if scope["subgraph"] is None else value["subgraphs"][scope["subgraph"]]["attributes"]
        if kind == "open":
            open_scope(value, rest[0])
        elif kind == "close":
            if len(value["stack"]) == 1:
                for key in WORKING:
                    value.pop(key)
                ctx._next_state(End)
                return pparse.AGAIN
            value["stack"].pop()
            members = list(scope["members"])
            value["subgraphs"][scope["subgraph"]]["nodes"] = members
            value["stack"][-1]["members"].update(scope["members"])
            # The closed subgraph is an operand of the statement around it.
            value["chain"] = scope["chain"] + [[[name, ""] for name in members]]
            value["statement"] = False
        elif kind == "defaults":
            word, found = rest
            (attributes if word == "graph" else scope[word]).update(found)
        elif kind == "attribute":
            attributes[rest[0]] = rest[1]
        elif kind == "node":
            mention(value, rest[0])
            value["chain"] = [[[rest[0], rest[1]]]]
            value["statement"] = True
        return pparse.AGAIN

    def _tail(self, ctx: Any, value: Dict[str, Any]) -> object:
        """After an operand: another edge, or the statement's attributes."""

        def parse(tokens: Tokens) -> tuple:
            edge = tokens.punct("->", "--")
            if edge is None:
                return "end", attribute_lists(tokens)
            if (edge == "->") != value["directed"]:
                raise pparse.UnsupportedFormatException(f"{edge} does not fit this kind of DOT graph")
            opened, name = subgraph_start(tokens)
            if opened:
                return "open", name
            return "node", node_id(tokens)

        kind, found = unit(ctx, parse)
        if kind == "end":
            finish(value, found)
        elif kind == "open":
            open_scope(value, found)
        else:
            mention(value, found[0])
            value["chain"].append([list(found)])
        return pparse.AGAIN


class End(DotState):
    """Only white space and comments may follow; a file may hold further graphs, which stay opaque."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        rest = bytes(ctx.peek(MAX_WINDOW))
        tokens = Tokens(rest + b"\n")
        try:
            tokens.peek()
            trailing = True
        except Need:
            trailing = False
        except pparse.UnsupportedFormatException:
            trailing = True
        if trailing:
            start = ctx.tell()
            node._value["regions"].append(
                dict(kind="opaque", name="after the first graph", offset=start, length=None, evidence="not white space")
            )
        else:
            ctx.skip(len(rest))
        ctx._next_state(Complete)
        return pparse.ASCEND
