# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests for streaming the Engram table of Qwen4 models from disk (stream_engram),
# using a tiny randomly initialized Qwen4-Exp model saved to a temporary directory.

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import torch
from test_fused_experts import make_abliteration, tiny_qwen4, uniform_parameters
from transformers.core_model_loading import Concatenate
from transformers.models.qwen4_exp import Qwen4ExpForCausalLM
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding

from heretic.config import QuantizationMethod
from heretic.engram import (
    ENGRAM_KEY_MAPPING,
    EngramPlaceholder,
    attach_engram_tables,
    count_engram_parameters,
    prepare_engram_tables,
    skip_engram_loading,
)
from heretic.model import Model
from heretic.modifiers.abliteration import RowNormalization


def engram_weights(model: torch.nn.Module) -> list[torch.Tensor]:
    return [
        module.ngram_embedding.weight
        for module in model.modules()
        if isinstance(module, Qwen4ExpTextNGramEmbedding)
    ]


class EngramStreamingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.checkpoint = str(root / "checkpoint")
        self.cache = str(root / "cache")
        self.reference = tiny_qwen4()
        # Small shards, so the checkpoint is split like the real one.
        self.reference.save_pretrained(self.checkpoint, max_shard_size="20KB")
        self.reference = Qwen4ExpForCausalLM.from_pretrained(self.checkpoint).eval()
        torch.manual_seed(2)
        self.input_ids = torch.randint(2, 128, (2, 9))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def logits(self, model: torch.nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return model(input_ids=self.input_ids).logits

    def load_streamed(self) -> Model:
        model = object.__new__(Model)
        model.settings = cast(
            Any,
            SimpleNamespace(
                model=self.checkpoint,
                quantization=QuantizationMethod.NONE,
            ),
        )
        model.engram_tables = prepare_engram_tables(self.checkpoint, None, self.cache)
        model.trusted_models = set()
        model.needs_reload = False
        model.model = cast(Any, model._from_pretrained(self.checkpoint).eval())
        return model

    def test_checkpoint_is_sharded(self) -> None:
        with open(Path(self.checkpoint) / "model.safetensors.index.json") as file:
            keys = json.load(file)["weight_map"]
        shards = [key for key in keys if ".ngram_embedding.shard_" in key]
        self.assertEqual(len(shards), 4)

    def test_prepare_writes_contiguous_table_once(self) -> None:
        tables = prepare_engram_tables(self.checkpoint, None, self.cache)
        self.assertEqual(len(tables), 1)
        (table,) = tables
        (expected,) = engram_weights(self.reference)
        self.assertEqual(table.shape, tuple(expected.shape))
        self.assertTrue(torch.equal(table.open(), expected))

        modified = table.path.stat().st_mtime_ns
        (again,) = prepare_engram_tables(self.checkpoint, None, self.cache)
        self.assertEqual(again.path, table.path)
        self.assertEqual(table.path.stat().st_mtime_ns, modified)

    def test_no_tables_for_models_without_engram(self) -> None:
        from test_fused_experts import tiny_qwen3_moe

        path = str(Path(self.tmp.name) / "qwen3")
        tiny_qwen3_moe().save_pretrained(path)
        self.assertEqual(prepare_engram_tables(path, None, self.cache), [])

    def test_loading_never_reads_the_shards(self) -> None:
        tables = prepare_engram_tables(self.checkpoint, None, self.cache)
        # The shards are only ever combined by the loader's concatenation step,
        # which is also used for other weights (e.g. experts), so only Engram data fails.
        original_convert = Concatenate.convert

        def convert(
            self: Any,
            input_dict: dict,
            source_patterns: list[str],
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            if any(
                "engram" in pattern or "ngram" in pattern for pattern in source_patterns
            ):
                raise AssertionError("Engram shards were loaded")
            return original_convert(self, input_dict, source_patterns, *args, **kwargs)

        with (
            mock.patch.object(Concatenate, "convert", convert),
            skip_engram_loading(),
        ):
            model = Qwen4ExpForCausalLM.from_pretrained(
                self.checkpoint, key_mapping=ENGRAM_KEY_MAPPING
            )
        placeholders = [
            module
            for module in model.modules()
            if isinstance(module, EngramPlaceholder)
        ]
        self.assertEqual(len(placeholders), 1)
        self.assertEqual(attach_engram_tables(model, tables), 1)
        # The class is restored after loading.
        self.assertFalse(
            isinstance(
                Qwen4ExpTextNGramEmbedding(
                    model.config, 32, layer_idx=0, ple_layer_index=0
                ).ngram_embedding,
                EngramPlaceholder,
            )
        )

    def test_streamed_model_matches_loaded_model(self) -> None:
        model = self.load_streamed()
        (streamed,) = engram_weights(model.model)
        (loaded,) = engram_weights(self.reference)
        self.assertEqual(streamed.device.type, "cpu")
        self.assertFalse(streamed.requires_grad)
        self.assertTrue(torch.equal(streamed, loaded))
        self.assertEqual(count_engram_parameters(model.model), loaded.numel())
        self.assertTrue(
            torch.equal(self.logits(model.model), self.logits(self.reference))
        )

    def test_saved_model_is_complete(self) -> None:
        model = self.load_streamed()
        saved = str(Path(self.tmp.name) / "saved")
        model.model.save_pretrained(saved)
        reloaded = Qwen4ExpForCausalLM.from_pretrained(saved).eval()
        reference_state = self.reference.state_dict()
        reloaded_state = reloaded.state_dict()
        self.assertEqual(sorted(reloaded_state), sorted(reference_state))
        for key, value in reference_state.items():
            self.assertTrue(torch.equal(reloaded_state[key], value), msg=key)

    def test_abliteration_on_streamed_model(self) -> None:
        model = self.load_streamed()
        abliteration = make_abliteration(model, RowNormalization.FULL)
        ctx = cast(Any, SimpleNamespace(get_model=lambda: model))
        abliteration.modify_model(
            ctx, uniform_parameters(model, include_fused_experts=True)
        )
        modified = self.logits(model.model)
        self.assertFalse(
            torch.allclose(modified, self.logits(self.reference), atol=1e-3)
        )

        # Merging and saving keeps the Engram table unchanged.
        merged = model.get_merged_model()
        saved = str(Path(self.tmp.name) / "merged")
        merged.save_pretrained(saved)
        reloaded = Qwen4ExpForCausalLM.from_pretrained(saved).eval()
        (reloaded_engram,) = engram_weights(reloaded)
        (reference_engram,) = engram_weights(self.reference)
        self.assertTrue(torch.equal(reloaded_engram, reference_engram))
        self.assertTrue(
            torch.allclose(self.logits(reloaded), modified, atol=1e-4, rtol=1e-4)
        )


if __name__ == "__main__":
    unittest.main()
