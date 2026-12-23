"""JSON layout. pparse lazy/json (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "json",
    "JSON text (.json)",
    "Readable text: objects of name: value pairs, arrays, strings, numbers. Many models keep their configuration or whole graph in JSON.",
    facts=["Text, usually UTF-8", "No weights unless written as numbers", "Order of names is not fixed"],
)
f = d.file("config.json", [
    P(1, "header", "{"),
    P(3, "meta", "\"model_type\": \"bert\""),
    P(3, "meta", "\"hidden_size\": 768"),
    P(4, "meta", "\"layers\": [ ... ]", "nested array"),
    P(2, "more", "more pairs"),
    P(1, "header", "}"),
])
d.closing("pparse records where every value starts and ends, so a large array can be found without loading it.")
d.save()
