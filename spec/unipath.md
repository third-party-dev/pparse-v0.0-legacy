# Unipaths: opening one object by its path

A unipath says which object a user means. It is a chain of URLs joined with `#`; each one is a dereference of
what the one before it gave, starting at a file:

```
file:///data/weights.tar.gz#dat+gzip:/#ns+tar:/model.safetensors#ns+safetensors:/layer1.weight
```

A host follows the chain when it is asked to and loads only what the chain goes through. Nodes do not know
their unipaths and the store keeps none. The chain can be given as one string or as a list of URLs. A `#` or `%` in a file name
is written `%23` or `%25` in a `file:` URL. The reference
implementations are `rust/pparse-core/src/unipath.rs` and `driver/resolve.rs`, and
`python/thirdparty/pparse/unipath.py`; `pparse get UNIPATH` is the command.

## Parts

| Part | Gives |
|---|---|
| `file:///dir/name` | The bytes of a file. Only as the first part. `file:/dir/name` and `file://localhost/dir/name` are the same. A first part without a scheme is a path as the file system spells it, without escapes; it may be relative. |
| `dat+CODEC:/` | The bytes a codec decodes from the object (`dat+gzip:/`). `id.*` chooses a stream when there are several; without it more than one is an error. |
| `dat+slice:/?offset=N&length=N` | A range of the object's bytes. |
| `dat:/` | The object's bytes as they are; a place to put `is.*` keys. |
| `ns+FORMAT:/NAME` | The object called NAME in the format. |
| `ns+FORMAT:/` | The object itself, read as the format. |
| `ns+pparse:/I/J?id.parser=P&id.pversion=V` | A node by its child positions under a parser's root. `id.fixed` is the hex sha256 of the encoded fixed state, for a parser opened with one. |

CODEC and FORMAT are what manifests list in `unipath-drivers` (`dat+gzip`, `ns+tar`), or for `ns` the name of a
profile (`ns+tflite`). In a URL, `%XX` is a byte. Query keys that begin with `id.`, `is.`, `hint.` or `cred.` are
filters; others belong to the driver, and a `~` before one of those is dropped. An unknown key is an error.

**The bytes of an object** are those of its `data` child if it has one (an archive's entry), else its span (a
tensor's elements). A part that reads bytes works on these.

**Reusing the tree.** A part first looks for a node that already holds the same bytes, opened with the same parser and
fixed state: under the object, then among the roots. Only without one it adds a root.

**The end.** A chain that ends at bytes nothing has opened (a file, a slice) opens them with the parser that
[identification.md](identification.md) gives. No parser, or several, is an error.

## Names

NAME is looked for in this order:

1. The children of the format's root whose value has a `name` that equals it, byte for byte.
2. The same in the lists beside them. So `ns+pytorch:/weight` is a tensor, and `ns+pytorch:/archive/data.pkl` is
   an entry of the archive it is stored in.
3. In a format whose objects have no names, keys and positions separated by `/`, as in a JSON pointer: `~1` is a `/` in a
   key, `~0` a `~`. The walk starts at the one part of the root that holds something (a document's root, a pickle's
   value) and goes through what was parsed from a value. A step into a list is a decimal position from 0; a step into
   an object is a text key, or else an integer key.

`id.KEY=VALUE` keeps the objects whose value has KEY equal to VALUE; numbers are written in decimal, booleans as
`true` and `false`. `id.occurrence` then picks one: a number from 1, or `last`, which is the default.
The last one is what unpacking an archive leaves behind.

## References to other files

A manifest's `claims` names the fields of a node that hold a companion's file name (`shard` in a safetensors index).
When a part reaches such a node, the walk goes on in that file, next to the one the reference is in: it is opened with
the parser that identifies it, and the object with the same NAME is selected there. Both files can be entries of
one archive. `id.shard` accepts the name as the index has it, or the `file:` URL of the companion.

A reference must name something in its own directory or below it: an absolute name or a `..` is an error. A chain goes
through at most 8 references.

## Checks

`is.*` keys are checked on what their part gave, and a mismatch is an error:

- `is.size`: the number of bytes.
- `is.hash`: `ALGORITHM:LENGTH:OFFSET:HEX`, or `ALGORITHM:HEX`; several are separated by commas. LENGTH and OFFSET may
  be empty: the rest of the bytes, and 0. pparse computes `sha256` and `crc32`.

Other `is.*` keys and algorithms are not checked; a host tells the user which. `hint.*` and `cred.*` are ignored.

## Not part of this

Identities (a UUID for each step of a path) are a separate, parked decision.
