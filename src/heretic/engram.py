# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Streaming of Engram tables (the huge n-gram embedding of Qwen4 models) from disk.

Qwen4 models read an n-gram embedding table of tens of gigabytes at one layer, but each
token only needs a few of its rows. Heretic never modifies the table, so instead of loading
it into (GPU) memory, it can stay on disk:

1. The checkpoint stores the table as many shards (`...ngram_embedding.shard_N.weight`),
   which Transformers concatenates into one tensor while loading. That would need the whole
   table in memory, so the shards are copied once into a single contiguous file in a cache
   directory instead.
2. While the model is loaded, the embedding module is replaced by a placeholder without
   parameters, and the shard keys are renamed (ENGRAM_KEY_MAPPING) so that Transformers'
   concatenation rule no longer matches them. They become unexpected keys and are never read.
3. After loading, the embedding gets a weight that is a read-only memory map of the cached
   file. Qwen4's n-gram embedding already moves the lookup to the device of its weight and
   the result back, so lookups run on the CPU and only touch the rows they use.

Saving the model writes the table like any other weight, so saved models are complete.
"""

import hashlib
import importlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from safetensors import safe_open
from torch import nn

# (module, class, attribute) of n-gram embedding modules whose table can be streamed.
ENGRAM_MODULES = [
    (
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "Qwen4ExpTextNGramEmbedding",
        "ngram_embedding",
    ),
]

# Passed as key_mapping to from_pretrained while streaming. Without it, Transformers would
# still read and concatenate the shards (and then discard the result as unexpected).
# The new name must not contain "ngram_embedding.shard_", or the rule would still match.
ENGRAM_KEY_MAPPING = {r"ngram_embedding\.shard_": "heretic_streamed_engram_part_"}

_SHARD_KEY = re.compile(
    r"^(?P<prefix>.+\.ngram_embedding)\.shard_(?P<index>\d+)\.weight$"
)

_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


@dataclass
class EngramTable:
    # Checkpoint key prefix, e.g. "model.language_model.layers.1.ple.ple_embedding.ngram_embedding".
    prefix: str
    # Contiguous table file in the cache directory.
    path: Path
    dtype: torch.dtype
    shape: tuple[int, int]

    @property
    def nbytes(self) -> int:
        return self.shape[0] * self.shape[1] * torch.finfo(self.dtype).bits // 8

    def open(self) -> torch.Tensor:
        """A read-only, lazily loaded memory map of the table."""
        # shared=False maps the file privately: pages are read on first access
        # and can be dropped again by the kernel, and nothing is ever written back.
        return torch.from_file(
            str(self.path),
            shared=False,
            size=self.shape[0] * self.shape[1],
            dtype=self.dtype,
        ).view(self.shape)


class EngramPlaceholder(nn.Module):
    """Stands in for an n-gram embedding while the model is loaded (has no parameters)."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("The Engram table has not been attached (stream_engram).")


def _layer_suffix(name: str) -> str:
    # Checkpoint keys and module names can differ in their prefix
    # (e.g. "model.language_model.layers.1..." vs. "model.layers.1..."),
    # so tables are matched from the layer index on.
    match = re.search(r"(?:^|\.)(layers\.\d+\..*)$", name)
    return match.group(1) if match else name


def _resolve(model: str, filename: str, revision: str | None) -> str | None:
    if os.path.isdir(model):
        path = os.path.join(model, filename)
        return path if os.path.isfile(path) else None
    try:
        return hf_hub_download(model, filename, revision=revision)
    except EntryNotFoundError:
        return None


def _checkpoint_weight_map(model: str, revision: str | None) -> dict[str, str]:
    index_path = _resolve(model, "model.safetensors.index.json", revision)
    if index_path is not None:
        with open(index_path, encoding="utf-8") as file:
            return json.load(file)["weight_map"]

    single_path = _resolve(model, "model.safetensors", revision)
    if single_path is not None:
        with safe_open(single_path, framework="pt") as file:
            return {key: "model.safetensors" for key in file.keys()}  # noqa: SIM118

    return {}


def prepare_engram_tables(
    model: str,
    revision: str | None,
    cache_dir: str,
    log: Any = print,
) -> list[EngramTable]:
    """
    Finds the sharded Engram tables of a checkpoint and makes sure that each has a contiguous
    copy in the cache directory (written once, shard by shard). Returns an empty list for
    checkpoints without Engram tables.
    """
    groups: dict[str, dict[int, tuple[str, str]]] = {}

    for key, filename in _checkpoint_weight_map(model, revision).items():
        match = _SHARD_KEY.match(key)
        if match:
            groups.setdefault(match["prefix"], {})[int(match["index"])] = (
                key,
                filename,
            )

    tables = []

    for prefix, shards in sorted(groups.items()):
        if sorted(shards) != list(range(len(shards))):
            raise ValueError(f"Engram table {prefix} has missing shards.")

        # Shapes and dtypes from the safetensors headers (no tensor data is read).
        parts = []
        for index in range(len(shards)):
            key, filename = shards[index]
            path = _resolve(model, filename, revision)
            if path is None:
                raise ValueError(f"Checkpoint file {filename} not found.")
            with safe_open(path, framework="pt") as file:
                tensor_slice = file.get_slice(key)
                shape = tuple(tensor_slice.get_shape())
                dtype = _DTYPES[tensor_slice.get_dtype()]
            parts.append((key, path, shape, dtype))

        dtypes = {dtype for _, _, _, dtype in parts}
        widths = {shape[1] for _, _, shape, _ in parts}
        if len(dtypes) != 1 or len(widths) != 1:
            raise ValueError(f"Engram table {prefix} has inconsistent shards.")

        dtype = dtypes.pop()
        shape = (sum(shape[0] for _, _, shape, _ in parts), widths.pop())

        # The cache file is identified by the checkpoint files it was copied from
        # (for the Hugging Face Hub, their paths contain the commit hash).
        identity = hashlib.sha256(
            json.dumps(
                [
                    model,
                    prefix,
                    [
                        (key, os.path.realpath(path), list(shape))
                        for key, path, shape, _ in parts
                    ],
                ]
            ).encode()
        ).hexdigest()[:16]
        directory = Path(cache_dir).expanduser()
        table = EngramTable(
            prefix=prefix,
            path=directory / f"{identity}.bin",
            dtype=dtype,
            shape=shape,
        )
        marker = directory / f"{identity}.json"

        if not (
            table.path.is_file()
            and table.path.stat().st_size == table.nbytes
            and marker.is_file()
        ):
            directory.mkdir(parents=True, exist_ok=True)
            log(
                f"* Copying Engram table [bold]{prefix}[/] ({table.nbytes / 2**30:.1f} GiB, "
                f"{len(parts)} shards) to [bold]{table.path}[/] (one time)..."
            )
            partial = table.path.with_suffix(".partial")
            with open(partial, "wb") as output:
                for key, path, _, _ in parts:
                    with safe_open(path, framework="pt") as file:
                        tensor = file.get_tensor(key).contiguous()
                    output.write(tensor.view(torch.uint8).numpy().tobytes())
                    del tensor
            if partial.stat().st_size != table.nbytes:
                raise ValueError(f"Engram table copy {partial} has the wrong size.")
            partial.replace(table.path)
            marker.write_text(
                json.dumps(
                    {
                        "model": model,
                        "prefix": prefix,
                        "dtype": str(dtype),
                        "shape": list(shape),
                        "shards": [key for key, _, _, _ in parts],
                    },
                    indent=2,
                )
            )

        tables.append(table)

    return tables


def _engram_classes() -> list[tuple[type[nn.Module], str]]:
    classes = []
    for module_name, class_name, attribute in ENGRAM_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, class_name, None)
        if cls is not None:
            classes.append((cls, attribute))
    return classes


@contextmanager
def skip_engram_loading() -> Iterator[None]:
    """
    While active, n-gram embedding modules are created with a parameterless placeholder
    instead of their table, so that loading a checkpoint never reads or allocates the table.
    """
    originals = []

    for cls, attribute in _engram_classes():
        original_init = cls.__init__

        def patched_init(
            self, *args, _original_init=original_init, _attribute=attribute, **kwargs
        ):
            _original_init(self, *args, **kwargs)
            embedding = getattr(self, _attribute)
            setattr(
                self,
                _attribute,
                EngramPlaceholder(embedding.num_embeddings, embedding.embedding_dim),
            )

        setattr(cls, "__init__", patched_init)  # noqa: B010
        originals.append((cls, original_init))

    try:
        yield
    finally:
        for cls, original_init in originals:
            setattr(cls, "__init__", original_init)  # noqa: B010


def attach_engram_tables(model: nn.Module, tables: list[EngramTable]) -> int:
    """
    Replaces every placeholder left by skip_engram_loading with an embedding whose weight
    is the memory-mapped table. Returns the number of attached tables.
    """
    by_suffix = {_layer_suffix(table.prefix): table for table in tables}
    attached = 0

    for name, module in list(model.named_modules()):
        for attribute_name, child in list(module.named_children()):
            if not isinstance(child, EngramPlaceholder):
                continue
            full_name = f"{name}.{attribute_name}" if name else attribute_name
            table = by_suffix.get(_layer_suffix(full_name))
            if table is None:
                raise ValueError(f"No Engram table found for {full_name}.")
            if table.shape != (child.num_embeddings, child.embedding_dim):
                raise ValueError(
                    f"Engram table {table.prefix} has shape {table.shape}, "
                    f"but {full_name} expects {(child.num_embeddings, child.embedding_dim)}."
                )
            embedding = nn.Embedding.from_pretrained(table.open(), freeze=True)
            setattr(module, attribute_name, embedding)
            attached += 1

    return attached


def count_engram_parameters(model: nn.Module) -> int:
    """The number of n-gram embedding parameters held in the model (streamed or not)."""
    count = 0
    for cls, attribute in _engram_classes():
        for module in model.modules():
            if isinstance(module, cls):
                embedding = getattr(module, attribute)
                weight = getattr(embedding, "weight", None)
                if isinstance(weight, torch.Tensor):
                    count += weight.numel()
    return count
