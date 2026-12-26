"""Tests of the Python host and of both hosts together.

Dumps are compared here, so the command lines that the tests run leave out the random UUID of the parse."""

import os

os.environ.setdefault("PPARSE_PARSE_ID", "none")
