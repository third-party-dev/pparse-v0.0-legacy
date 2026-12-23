"""The graph of a TorchScript archive, read from its ``code/`` source. The source is parsed, never executed.

TorchScript is serialized as a restricted Python dialect, so ``ast`` gives its syntax tree. Starting at the root
module's ``forward`` (or another method) calls to submodules and to functions of the archive are followed, which is
what ``torch.jit.freeze`` calls inlining; everything else is an operator node. ``if``, ``for`` and ``while`` are nodes
too; the nodes of their bodies name them as ``parent`` and say which ``block`` they are in.
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Tuple

MAX_NODES = 200_000
MAX_CALLS = 200
MAX_SOURCE = 16 << 20
_BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.FloorDiv: "floordiv", ast.Mod: "remainder",
           ast.Pow: "pow", ast.MatMult: "matmul", ast.BitAnd: "__and__", ast.BitOr: "__or__", ast.BitXor: "__xor__",
           ast.LShift: "__lshift__", ast.RShift: "__rshift__"}  # fmt: skip


class Value:
    """A named result of the graph (tensor or scalar)."""

    def __init__(self, name: str) -> None:
        self.name = name


class Module:
    """A module object: its path in the module tree and its TorchScript class."""

    def __init__(self, path: str, kind: str, state: Dict[str, Any]) -> None:
        self.path, self.kind, self.state = path, kind, state


class Refused(Exception):
    """The source has a form this reader does not know, or is too large."""


class TorchScriptGraph:
    """Build ``dict(nodes, edges, inputs, outputs, errors)``.

    Args:
        sources: Module name (``__torch__.torch.nn.modules.conv``) -> source text.
        submodule: ``(module, name) -> Module | tensor name | plain value | None`` for an attribute of a module object.
    """

    def __init__(self, sources: Dict[str, str], submodule: Any) -> None:
        self.submodule = submodule
        self.errors: List[str] = []
        self.classes: Dict[str, Dict[str, ast.FunctionDef]] = {}
        self.functions: Dict[str, ast.FunctionDef] = {}
        for name, source in sources.items():
            try:
                if len(source) > MAX_SOURCE:
                    raise Refused("source is too large")
                tree = ast.parse(source)
            except (SyntaxError, ValueError, RecursionError, MemoryError, Refused) as error:
                self.errors.append(f"{name}: {type(error).__name__}: {error}")
                continue
            for item in tree.body:
                if isinstance(item, ast.ClassDef):
                    self.classes[f"{name}.{item.name}"] = {f.name: f for f in item.body if isinstance(f, ast.FunctionDef)}
                elif isinstance(item, ast.FunctionDef):
                    self.functions[f"{name}.{item.name}"] = item
        self.nodes: List[Dict[str, Any]] = []
        self.names: Dict[str, int] = {}
        self.block: Tuple[Optional[int], Optional[str]] = (None, None)
        self.scope = ""

    def build(self, root: Module, method: str = "forward") -> Dict[str, Any]:
        function = self.classes.get(root.kind, {}).get(method)
        inputs: List[str] = []
        outputs: List[str] = []
        if function is None:
            self.errors.append(f"{root.kind} has no method {method}")
        else:
            arguments = [Value(self._name(arg.arg)) for arg in function.args.args[1:]]
            inputs = [argument.name for argument in arguments]
            try:
                outputs = _names(self._call(function, [root, *arguments], {}, 0))
            except (Refused, RecursionError) as error:
                self.errors.append(f"{method}: {error or 'nested too deeply'}")
        producers = {name: node["index"] for node in self.nodes for name in node["outputs"]}
        edges = [dict(producer=producers[name], tensor=name, consumer=node["index"])
                 for node in self.nodes for name in node["inputs"] if name in producers]
        return dict(nodes=self.nodes, edges=edges, inputs=inputs, outputs=outputs, errors=self.errors)

    # ----- nodes and names -----
    def _name(self, wanted: str) -> str:
        count = self.names.get(wanted, 0)
        self.names[wanted] = count + 1
        return wanted if not count else f"{wanted}:{count}"

    def _node(self, op_type: str, inputs: List[Any], attributes: Dict[str, Any], outputs: int = 1, hint: str = "") -> List[Value]:
        if len(self.nodes) >= MAX_NODES:
            raise Refused(f"stopped after {MAX_NODES} nodes")
        index = len(self.nodes)
        prefix = f"{self.scope}." if self.scope else ""
        results = [Value(self._name(f"{prefix}{hint or op_type.split('::')[-1]}")) for _ in range(outputs)]
        names = [name for value in inputs for name in _names(value)]
        self.nodes.append(dict(index=index, name=results[0].name if results else f"{prefix}{op_type}.{index}", op_type=op_type, inputs=names,
                               outputs=[value.name for value in results], attributes=attributes, scope=self.scope,
                               parent=self.block[0], block=self.block[1]))
        return results

    # ----- statements -----
    def _call(self, function: ast.FunctionDef, args: List[Any], keywords: Dict[str, Any], depth: int) -> Any:
        if depth > MAX_CALLS:
            raise Refused("calls are nested too deeply")
        parameters = function.args.args
        defaults = function.args.defaults
        env: Dict[str, Any] = {}
        for parameter, default in zip(parameters[len(parameters) - len(defaults) :], defaults):
            env[parameter.arg] = self._expression(default, {}, depth)
        env.update({parameter.arg: value for parameter, value in zip(parameters, args)})
        env.update(keywords)
        scope = self.scope
        if args and isinstance(args[0], Module):
            self.scope = args[0].path
        try:
            return self._body(function.body, env, depth)
        finally:
            self.scope = scope

    def _body(self, body: List[ast.stmt], env: Dict[str, Any], depth: int) -> Any:
        """Run statements over ``env``; the value of ``return``, if one is reached."""
        for item in body:
            if isinstance(item, ast.Return):
                return self._expression(item.value, env, depth) if item.value is not None else None
            if isinstance(item, ast.Assign) and len(item.targets) == 1:
                self._assign(item.targets[0], item.value, env, depth)
            elif isinstance(item, ast.AnnAssign):
                if item.value is not None:
                    self._assign(item.target, item.value, env, depth)
            elif isinstance(item, ast.Expr):
                self._expression(item.value, env, depth)
            elif isinstance(item, ast.If):
                condition = self._expression(item.test, env, depth)
                self._control("prim::If", [condition], {"then": item.body, "else": item.orelse}, env, depth)
            elif isinstance(item, ast.While):
                self._control("prim::Loop", [self._expression(item.test, env, depth)], {"body": item.body}, env, depth)
            elif isinstance(item, ast.For):
                over = self._expression(item.iter, env, depth)
                if isinstance(item.target, ast.Name):
                    env[item.target.id] = Value(self._name(item.target.id))
                self._control("prim::Loop", [over], {"body": item.body}, env, depth)
            elif isinstance(item, ast.With):
                for entry in item.items:
                    self._expression(entry.context_expr, env, depth)
                found = self._body(item.body, env, depth)
                if found is not None:
                    return found
            elif isinstance(item, ast.FunctionDef):  # the body of a fork
                env[item.name] = _Method(None, item)
            elif isinstance(item, ast.Raise):
                self._node("prim::RaiseException", [], {}, 0)
            elif not isinstance(item, (ast.Pass, ast.Break, ast.Continue, ast.Assert)):
                raise Refused(f"unknown statement {type(item).__name__}")
        return None

    def _control(self, op_type: str, inputs: List[Any], blocks: Dict[str, List[ast.stmt]], env: Dict[str, Any], depth: int) -> None:
        """A control flow node. What its blocks assign and later code can see becomes the node's outputs."""
        self._node(op_type, inputs, _constants(inputs), 0)
        node = self.nodes[-1]
        before = self.block
        finals: Dict[str, Dict[str, Any]] = {}
        for block, body in blocks.items():
            inner = dict(env)
            self.block = (node["index"], block)
            returned = self._body(body, inner, depth)
            self.block = before
            finals[block] = {name: value for name, value in inner.items() if env.get(name) is not value}
            if returned is not None:
                finals[block]["return"] = returned
        for name in dict.fromkeys(name for found in finals.values() for name in found):
            merged = {block: found.get(name, env.get(name)) for block, found in finals.items()}
            if any(isinstance(value, Module) for value in merged.values()):
                continue  # ``a = self.a`` in a block names a module, it computes nothing
            result = Value(self._name(f"{self.scope}.{name}" if self.scope else name))
            env[name] = result
            node["outputs"].append(result.name)
            node["attributes"][result.name] = {block: _plain(value) for block, value in merged.items()}

    def _assign(self, target: ast.expr, value: ast.expr, env: Dict[str, Any], depth: int) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            names = [item.id if isinstance(item, ast.Name) else "_" for item in target.elts]
            result = self._expression(value, env, depth, outputs=len(names), hint=names[0])
            if isinstance(result, (list, tuple)) and len(result) == len(names):
                env.update(zip(names, result))
            else:
                env.update(zip(names, self._node("prim::TupleUnpack", [result], {}, len(names))))
        elif isinstance(target, ast.Name):
            env[target.id] = self._expression(value, env, depth, hint=target.id)
        elif isinstance(target, ast.Attribute):  # self.x = ...
            owner = self._expression(target.value, env, depth)
            path = f"{owner.path}.{target.attr}".lstrip(".") if isinstance(owner, Module) else target.attr
            self._node("prim::SetAttr", [self._expression(value, env, depth)], {"name": path}, 0)
        else:
            self._node("aten::_set_item", [self._expression(target.value, env, depth), self._expression(value, env, depth)], {}, 0)

    # ----- expressions -----
    def _expression(self, item: ast.expr, env: Dict[str, Any], depth: int, outputs: int = 1, hint: str = "") -> Any:
        if isinstance(item, ast.Constant):
            return item.value
        if isinstance(item, ast.Name):
            return env.get(item.id, _Symbol(item.id))
        if isinstance(item, (ast.List, ast.Tuple)):
            values = [self._expression(element, env, depth) for element in item.elts]
            return values if isinstance(item, ast.List) else tuple(values)
        if isinstance(item, ast.Dict):
            return {str(_plain(self._expression(k, env, depth))): self._expression(v, env, depth) for k, v in zip(item.keys, item.values) if k}
        if isinstance(item, ast.UnaryOp):
            value = self._expression(item.operand, env, depth)
            if isinstance(item.op, ast.USub) and isinstance(value, (int, float)):
                return -value
            name = {ast.USub: "aten::neg", ast.Not: "aten::__not__", ast.Invert: "aten::bitwise_not"}.get(type(item.op), "aten::positive")
            return self._node(name, [value], {}, 1, hint)[0]
        if isinstance(item, ast.BinOp):
            values = [self._expression(side, env, depth) for side in (item.left, item.right)]
            return self._node(f"aten::{_BINARY.get(type(item.op), 'op')}", values, _constants(values), 1, hint)[0]
        if isinstance(item, (ast.Compare, ast.BoolOp, ast.IfExp, ast.Subscript, ast.JoinedStr)):
            parts = [child for child in ast.iter_child_nodes(item) if isinstance(child, ast.expr)]
            values = [self._expression(part, env, depth) for part in parts]
            return self._node(f"prim::{type(item).__name__}", values, _constants(values), 1, hint)[0]
        if isinstance(item, ast.Slice):
            return [self._expression(part, env, depth) for part in (item.lower, item.upper, item.step) if part is not None]
        if isinstance(item, ast.Attribute):
            return self._attribute(self._expression(item.value, env, depth), item.attr, hint)
        if isinstance(item, ast.Call):
            return self._invoke(item, env, depth, outputs, hint)
        raise Refused(f"unknown expression {type(item).__name__}")

    def _attribute(self, owner: Any, name: str, hint: str) -> Any:
        if isinstance(owner, _Symbol):
            return Value(f"CONSTANTS.{name}") if owner.name == "CONSTANTS" else _Symbol(f"{owner.name}.{name}")
        if isinstance(owner, Module):
            found = self.submodule(owner, name)
            if found is not None:
                return found
            if name in self.classes.get(owner.kind, {}):
                return _Method(owner, self.classes[owner.kind][name])
            return _Constant(f"{owner.path}.{name}".lstrip("."))
        if isinstance(owner, Value):
            return _Method(owner, name)
        return _Symbol(name)

    def _invoke(self, item: ast.Call, env: Dict[str, Any], depth: int, outputs: int, hint: str) -> Any:
        target = self._expression(item.func, env, depth)
        args = [self._expression(arg, env, depth) for arg in item.args]
        keywords = {keyword.arg or "**": self._expression(keyword.value, env, depth) for keyword in item.keywords}
        if isinstance(target, _Method):
            if isinstance(target.function, ast.FunctionDef):
                owner = [] if target.owner is None else [target.owner]
                return self._call(target.function, owner + args, keywords, depth + 1)
            return self._result(f"method::{target.function}", [target.owner, *args], keywords, outputs, hint)
        name = target.name if isinstance(target, _Symbol) else "call"
        if name in ("annotate", "unchecked_cast") and len(args) == 2:  # a type for the checker, no computation
            return args[1]
        if name == "getattr" and len(args) == 2 and isinstance(args[1], str):  # an attribute whose name is no identifier
            return self._attribute(args[0], args[1], hint)
        if name in self.functions:
            return self._call(self.functions[name], args, keywords, depth + 1)
        if name.startswith("torch."):
            name = "aten::" + name[len("torch.") :]
        elif name.startswith("ops."):
            name = "::".join(name[len("ops.") :].rsplit(".", 1))
        else:
            name = "prim::" + name
        return self._result(name, args, keywords, outputs, hint)

    def _result(self, name: str, args: List[Any], keywords: Dict[str, Any], outputs: int, hint: str) -> Any:
        found = self._node(name, [*args, *keywords.values()], _constants(args, keywords), outputs, hint)
        return found[0] if outputs == 1 else tuple(found)


class _Symbol:
    def __init__(self, name: str) -> None:
        self.name = name


class _Constant(Value):
    """A plain attribute of a module, by path."""


class _Method:
    def __init__(self, owner: Any, function: Any) -> None:
        self.owner, self.function = owner, function


def _names(value: Any) -> List[str]:
    if isinstance(value, Value):
        return [value.name]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [name for item in value for name in _names(item)]
    return [f"{value.path}"] if isinstance(value, Module) else []


def _plain(value: Any) -> Any:
    """A value for the output: names of results become ``{"ref": name}``."""
    if isinstance(value, Value):
        return {"ref": value.name}
    if isinstance(value, _Symbol):
        return value.name
    if isinstance(value, Module):
        return {"module": value.path}
    if isinstance(value, _Method):
        return "method"
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _constants(args: List[Any], keywords: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Arguments that are not single results, by position or keyword."""
    named = {**{str(index): value for index, value in enumerate(args)}, **(keywords or {})}
    return {key: _plain(value) for key, value in named.items() if not isinstance(value, (Value, Module))}
