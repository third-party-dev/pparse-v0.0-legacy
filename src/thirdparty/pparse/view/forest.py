"""Shared Graph-view shape for tree ensembles (LightGBM, CatBoost).

One graph node per tree (``op_type`` ``DecisionTree``) from the used features to the class score it adds
to, with the tree itself as a nested ``subgraph`` of split and leaf nodes whose edges are the branches.
"""

from typing import Any, Dict, List


def tree_node(index: int, output: str, splits: List[Dict[str, Any]], leaves: List[Any], errors: List[str]) -> Dict[str, Any]:
    """``splits``: ``{feature, children: [(is_leaf, index), ...], **attributes}``; split 0 is the root."""
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    parents = [0] * (len(splits) + len(leaves))
    for number, split in enumerate(splits):
        attributes = {key: value for key, value in split.items() if key not in ("feature", "children")}
        nodes.append(dict(index=number, op_type="Split", inputs=[split["feature"]], attributes=attributes))
        for branch, (is_leaf, child) in enumerate(split["children"]):
            if not 0 <= child < (len(leaves) if is_leaf else len(splits)) or (not is_leaf and child <= number):
                errors.append(f"tree {index}: split {number} has an invalid child")
                continue
            target = child + len(splits) if is_leaf else child
            parents[target] += 1
            edges.append(dict(producer=number, consumer=target, branch=branch))
    for number, value in enumerate(leaves):
        nodes.append(dict(index=len(splits) + number, op_type="Leaf", inputs=[], attributes=dict(value=value)))
    if splits and any(count != 1 for count in parents[1:]):
        errors.append(f"tree {index}: nodes are not each reached exactly once")
    return dict(
        index=index,
        name=f"tree{index}",
        op_type="DecisionTree",
        inputs=list(dict.fromkeys(split["feature"] for split in splits)),
        outputs=[output],
        attributes=dict(leaves=len(leaves), splits=len(splits)),
        subgraph=dict(nodes=nodes, edges=edges),
    )
