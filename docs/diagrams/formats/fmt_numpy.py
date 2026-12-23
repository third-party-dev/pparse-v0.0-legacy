"""NumPy NPY / NPZ layout. Source: docs/formats/FORMAT-numpy.md (File map, Structures and tensors)."""

from layout import Layout, P

d = Layout(
    "numpy",
    "NumPy array files (.npy, .npz)",
    "An .npy file is one array: a short signature, a text description, then the raw values. An .npz is a zip of .npy files.",
    facts=["Starts with \\x93NUMPY", "Header is a Python dictionary as text", "Byte order is written in the type, e.g. <f4",
           "Header padded with spaces, ends with a newline"],
)
f = d.file("array.npy", [
    P(1.6, "magic", "\\x93NUMPY", "6 bytes"),
    P(1.2, "header", "version", "2 bytes"),
    P(1.4, "header", "length", "2 or 4 bytes"),
    P(5, "meta", "description", "type, order, shape"),
    P(1, "pad", "spaces", "then newline"),
    P(8, "data", "array values", "shape × item size bytes"),
], ruler=["0", "6", "8", "10 or 12", None, None, None])
d.zoom(f, 3, "The description is a small dictionary written as text", [
    P(3, "meta", "'descr'", "'<f4' little-endian float32"),
    P(3, "meta", "'fortran_order'", "False: row by row"),
    P(3, "meta", "'shape'", "(3, 4)"),
])
z = d.file("arrays.npz", [
    P(4, "nested", "weights.npy", "zip entry"),
    P(4, "nested", "bias.npy", "zip entry"),
    P(2, "more", "more entries"),
    P(2.6, "index", "zip directory", "list of entries"),
], note="or several named arrays in one zip")
d.closing("Arrays of Python objects hold a pickle instead of raw values; pparse hands that part to its pickle parser.")
d.save()
