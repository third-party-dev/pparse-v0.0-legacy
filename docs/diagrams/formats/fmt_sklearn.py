"""scikit-learn layout. Source: docs/formats/FORMAT-sklearn.md, FORMAT-joblib.md."""

from layout import Layout, P

d = Layout(
    "sklearn",
    "scikit-learn model (.pkl, .joblib)",
    "A pickle of an estimator object: a class reference, a dictionary of settings and learned values, and NumPy arrays for the large ones.",
    facts=["A pickle stream", "joblib puts array bytes inline", "Read without running the pickle"],
)
f = d.file("model.pkl", [
    P(1.2, "header", "PROTO"),
    P(3, "meta", "class", "RandomForestClassifier"),
    P(3, "meta", "settings", "n_estimators, ..."),
    P(4, "data", "learned values", "arrays, trees"),
    P(2.4, "meta", "_sklearn_version"),
    P(1, "header", "STOP"),
])
d.zoom(f, 3, "A learned array", [
    P(3, "meta", "reconstruct", "numpy class"),
    P(2.4, "meta", "shape, dtype"),
    P(6, "data", "raw bytes"),
])
d.closing("Trees, coefficients and vocabularies are found by their names in the settings dictionary.")
d.save()
