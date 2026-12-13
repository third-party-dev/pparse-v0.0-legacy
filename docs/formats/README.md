# Format knowledge

One `FORMAT-<name>.md` per file format: what is known about its layout, with
sources and evidence levels. These are long-lived references; implementation
plans built from them live in the format's Backlog task (`pparse <format>`).

The template and the process that produces these documents are in
[`docs/plans/SKILL-ai-artifact-parser.md`](../plans/SKILL-ai-artifact-parser.md) (§6).

[`FORMAT-MISSING.md`](FORMAT-MISSING.md) is not a format document: it lists the formats that Netron reads and
that pparse has no parser, no `FORMAT-<name>.md` and no Backlog task for, with the Netron version it was
compared against. Use it to decide which formats to add next; remove an entry when its task or document is
created.
