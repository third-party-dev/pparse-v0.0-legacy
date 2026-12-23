"""The safetensors index parser (``model.safetensors.index.json``) as a Python RPC plugin (M3 stage 5).

The file is JSON: ``{"metadata": {...}, "weight_map": {tensor name: shard file name}}``. The plugin asks the
host for a ``json`` child over its bytes and reads the tree with ``deref``, a page of keys at a time.

Tree: root value ``{tensor_count, shard_count, metadata}``; one ``ref`` child per ``weight_map`` entry in file
order (value ``{name, shard}``; an error on it when the shard name is not text); then one ``shard`` child
per distinct shard file in first-use order (value ``{name, tensors}``).

Companion files: the manifest claims the shards (anchor ``*.safetensors.index.json``, members role ``shard``,
pattern ``*.safetensors``), so ``shard`` in a ``ref`` names a companion file: a unipath that reaches the ref
goes on to the tensor of that name in the file (spec/unipath.md).

Run: ``python -m thirdparty.pparse.examples.safetensors_index``; record with the SDK's ``record=`` for the port.
"""

from thirdparty.pparse import msg, sdk
from thirdparty.pparse.cbor import PairMap

PAGE = 64
META_PAGE = 64
PROBE_WINDOW = 64 << 10  # how much of a source the probe reads


def failed(state, code, message):
    return msg.Output(state, [], [], msg.Failed(msg.StepError(code, message)))


def again(state, ops=()):
    return msg.Output(state, list(ops), [], msg.Again())


def wait(state, *requests):
    return msg.Output(state, [], list(requests), msg.Wait())


def reply(input, rid):
    for r in input.replies:
        if r.id == rid:
            return r.result
    return None


def items(result):
    """The scalars of a deref list reply, or None."""
    if not isinstance(result, msg.DerefReply) or not isinstance(result.result, msg.DerefList):
        return None
    out = []
    for it in result.result.items:
        if not isinstance(it, msg.DerefScalar):
            return None
        out.append(it.value)
    return out


class SafetensorsIndex(sdk.Plugin):
    def manifest(self):
        return msg.Manifest(
            id="safetensors_index",
            version="0.1.0",
            kind="rpc",
            abi_version=1,
            architecture=None,
            roles=["parser"],
            identification=msg.Identification(
                extensions=[".safetensors.index.json"],
                magic=[],
                rank="structure",
                supersedes=["json"],
                load_policy=msg.Full(),
                claims=[msg.Claim("*.safetensors.index.json", [["shard", "*.safetensors"]], [])],
                container=None,
            ),
            profiles=[],
            unipath_drivers=["ns+safetensors-index"],
            value_layout_cddl=None,
            runtime_requirements=["python>=3.9"],
        )

    def probe(self, name, input, fixed):
        """An object with a ``weight_map`` near its beginning."""
        span = input.span
        length = min(PROBE_WINDOW, span.length)
        if not input.windows:
            return [msg.BytesReq(1, [msg.Range(span.source, span.offset, length)])]
        data = bytes(input.windows[0].data)
        if not data.lstrip(b" \t\r\n").startswith(b"{"):
            return False
        if b'"weight_map"' in data:
            return True
        return False if length == span.length else None

    def step(self, input, fixed):
        state, span = input.state, input.span
        if state is None:
            r = reply(input, 1)
            if r is None:
                return wait(state, msg.ChildReq(1, "json", msg.Empty(), ["init", "object", False], span, True, True, "object"))
            if isinstance(r, msg.ErrorReply):
                code = "truncated" if r.error.code == "truncated" else "malformed"
                return failed(state, code, "the index is not a valid JSON object")
            if not isinstance(r, msg.ChildReply):
                return failed(state, "internal", "unexpected reply")
            return again(["meta", r.node])
        kind = state[0]
        header = state[1]
        if kind == "meta":
            # `metadata` is optional; read it whole (it is a small map of scalars).
            r2 = reply(input, 2)
            if r2 is None:
                req = lambda i, op: msg.DerefReq(i, header, ["metadata"], op, False)
                return wait(state, req(2, "value"), req(3, ("keys", 0, META_PAGE)), req(4, ("values", 0, META_PAGE)))
            meta = None
            if isinstance(r2.result, msg.DerefObject):
                keys, vals = items(reply(input, 3)), items(reply(input, 4))
                if keys is None or vals is None:
                    return failed(state, "malformed", "metadata must be an object of scalars")
                meta = list(zip(keys, vals))
            elif not isinstance(r2.result, msg.DerefMissing):
                return failed(state, "malformed", "metadata must be an object")
            return again(["wm", header, 0, 0, [], meta])
        if kind == "wm":
            _, _, frm, count, shards, meta = state
            shards = [list(s) for s in shards]  # the state given is not changed
            r2 = reply(input, 5)
            if r2 is None:
                req = lambda i, op: msg.DerefReq(i, header, ["weight_map"], op, False)
                if frm == 0:
                    return wait(state, req(5, "value"), req(6, ("keys", 0, PAGE)), req(7, ("values", 0, PAGE)))
                return wait(state, req(5, "len"), req(6, ("keys", frm, PAGE)), req(7, ("values", frm, PAGE)))
            if frm == 0 and not isinstance(r2.result, msg.DerefObject):
                return failed(state, "malformed", "the index has no weight_map object")
            keys, vals = items(reply(input, 6)), items(reply(input, 7))
            if keys is None or vals is None or len(keys) != len(vals):
                return failed(state, "internal", "the weight_map could not be read")
            ops = []
            for k, v in zip(keys, vals):
                ref = len(ops)
                ops.append(msg.AddOp(ref, msg.SelfNode(), "ref", None, PairMap((("name", k), ("shard", v if isinstance(v, str) else None)))))
                if not isinstance(v, str):
                    ops.append(msg.ErrorOp(msg.Local(ref), msg.StepError("malformed", "the shard of a tensor must be a file name")))
                    continue
                for s in shards:
                    if s[0] == v:
                        s[1] += 1
                        break
                else:
                    shards = shards + [[v, 1]]
            count += len(keys)
            if len(keys) < PAGE:
                n = len(ops)
                for i, (name, tensors) in enumerate(shards):
                    ops.append(msg.AddOp(n + i, msg.SelfNode(), "shard", None, PairMap((("name", name), ("tensors", tensors)))))
                total = [("tensor_count", count), ("shard_count", len(shards))]
                if meta is not None:
                    total.append(("metadata", PairMap(tuple(meta))))
                ops.append(msg.SetOp(msg.SelfNode(), [], PairMap(tuple(total))))
                return msg.Output(state, ops, [], msg.Done(span.length))
            return again(["wm", header, frm + len(keys), count, shards, meta], ops)
        return failed(state, "internal", "unknown state")


if __name__ == "__main__":
    import os

    raise SystemExit(sdk.serve(SafetensorsIndex(), record=os.environ.get("PPARSE_RECORD")))
