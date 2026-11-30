"""Context class for the XML (file format) parser."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse


class NodeContext(pparse.NodeContext):
    """XML parser context.

    The XML states create these fields lazily (``hasattr`` checks), so they are
    declared here but not initialized.
    """

    XML_FIELDS = (
        "_cur_attr_name",
        "_attr_name_builder",
        "_cur_text_node",
    )
