"""Exact Inkling tokenizer row length: the same count Halo uses to decide which rows fit in max_length 8192.

By default the tokenizer comes from the public model at the pinned revision (no token). Pass --tokenizer <dir> (or set
INKLING_TOKENIZER) to use a local copy of the model folder instead.
"""
from __future__ import annotations
import os
from pathlib import Path

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def add_tokenizer_args(ap) -> None:
    ap.add_argument("--tokenizer", default=os.environ.get("INKLING_TOKENIZER", MODEL),
                    help="HF model id (public, pinned revision) or a local model folder; default %(default)s")


def load_tokenizer(args):
    from transformers import AutoTokenizer
    if Path(args.tokenizer).is_dir():
        return AutoTokenizer.from_pretrained(str(args.tokenizer))
    return AutoTokenizer.from_pretrained(args.tokenizer, revision=REVISION, token=False)


def row_len(tok, row: dict) -> int:
    text = tok.apply_chat_template(row["messages"], tokenize=False)
    return len(tok(text, add_special_tokens=False)["input_ids"])
