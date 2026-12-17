"""SentencePiece model commands."""

from __future__ import annotations

import json
from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_sentencepiece(subparsers: Any) -> None:
    formats = register_format(subparsers, "sentencepiece")
    info = formats.add_parser("info", help="print provenance, special ids, regions and coverage as JSON")
    info.add_argument("path")
    info.set_defaults(func=sentencepiece_info)
    vocab = formats.add_parser("vocab", help="print the vocabulary as JSON lines (id, piece, score, type)")
    vocab.add_argument("--limit", type=int, default=None, help="stop after this many pieces")
    vocab.add_argument("path")
    vocab.set_defaults(func=sentencepiece_vocab)


def sentencepiece_info(args: Any) -> None:
    from thirdparty.pparse.view.sentencepiece import SentencePiece

    model = SentencePiece(tolerant=False).open_fpath(args.path)
    print(json.dumps(dict(metadata=model.metadata(), coverage=model.coverage(), regions=model.regions()), indent=2))


def sentencepiece_vocab(args: Any) -> None:
    from itertools import islice

    from thirdparty.pparse.view.sentencepiece import SentencePiece

    model = SentencePiece(tolerant=False).open_fpath(args.path)
    for entry in islice(model.pieces(), args.limit):
        print(json.dumps(entry, ensure_ascii=False))
