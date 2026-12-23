"""Hugging Face Transformers folder layout. Source: docs/formats/FORMAT-transformers.md."""

from layout import Layout, P

d = Layout(
    "transformers",
    "Hugging Face model folder (Transformers)",
    "A folder of files: config.json describes the architecture, an index maps each weight name to a shard, and the shards hold the tensors.",
    facts=["A folder, not one file", "Weights in safetensors or PyTorch files", "Index: weight name → shard", "Tokenizer files beside the model"],
)
f = d.file("model/", [
    P(2.4, "meta", "config.json", "architecture"),
    P(3, "index", "index.json", "weight name → shard"),
    P(3, "nested", "shard 1", "model-00001-of-00005"),
    P(3, "nested", "shard 2", "model-00002-of-00005"),
    P(1.6, "more", "more shards"),
    P(3, "meta", "tokenizer.json", "+ config"),
], note="folder contents")
d.link(f, 1, f, 2, "")
d.link(f, 1, f, 3, "weight_map")
d.zoom(f, 1, "The index file", [
    P(3, "meta", "metadata", "total size"),
    P(7, "index", "weight_map", "\"layers.0.attn.q.weight\": \"model-00001-...\""),
])
d.closing("A small model is one model.safetensors with no index; pparse opens each shard with its safetensors or PyTorch parser.")
d.save()
