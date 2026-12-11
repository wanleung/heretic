# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests for abliterating fused experts (all experts of a layer stored as one 3D parameter),
# using tiny randomly initialized Qwen3 MoE and Qwen4-Exp models on the CPU.

import copy
import unittest
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import torch
import torch.linalg as LA
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from torch import Tensor, nn
from transformers.models.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpTextConfig

from heretic.config import QuantizationMethod
from heretic.model import (
    FUSED_EXPERTS_COMPONENT,
    Model,
    fused_experts_weight,
    is_fused_experts,
)
from heretic.modifiers.abliteration import (
    Abliteration,
    Parameters,
    RowNormalization,
    WeightDistribution,
)
from heretic.modifiers.abliteration import Settings as AbliterationSettings

SEED = 42


def tiny_qwen3_moe() -> nn.Module:
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,  # ty: ignore[unknown-argument]
        num_experts=6,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    return Qwen3MoeForCausalLM(config).eval()


def tiny_qwen4() -> nn.Module:
    torch.manual_seed(0)
    config = Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=6,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        heads_per_ngram=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=2,
        output_gate_type="sigmoid",
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=1,
    )
    return Qwen4ExpForCausalLM(config).eval()


def make_model(hf_model: nn.Module) -> Model:
    # Bypasses Model.__init__, which downloads and test-generates;
    # everything exercised here only needs the wrapped Transformers model.
    model = object.__new__(Model)
    model.model = cast(Any, hf_model)
    model.settings = cast(
        Any,
        SimpleNamespace(
            quantization=QuantizationMethod.NONE,
            # Makes reset_model() take the fast path (zeroing the adapters).
            model=cast(Any, hf_model).config.name_or_path,
        ),
    )
    model.needs_reload = False
    return model


def make_abliteration(
    model: Model,
    row_normalization: RowNormalization,
    modify_fused_experts: bool = True,
) -> Abliteration:
    abliteration = object.__new__(Abliteration)
    abliteration.settings = AbliterationSettings(
        row_normalization=row_normalization,
        modify_fused_experts=modify_fused_experts,
    )
    abliteration.heretic_settings = cast(Any, SimpleNamespace(seed=SEED))
    hidden_size = model.model.config.hidden_size
    torch.manual_seed(1)
    abliteration.residual_directions = F.normalize(
        torch.randn(len(model.get_layers()) + 1, hidden_size), p=2, dim=1
    )
    abliteration.lora_rank = (
        abliteration.settings.full_normalization_lora_rank
        if row_normalization == RowNormalization.FULL
        else 1
    )
    model.apply_lora(abliteration.lora_rank, fused_experts=modify_fused_experts)
    return abliteration


def uniform_parameters(model: Model, include_fused_experts: bool) -> Parameters:
    # Weight 1.0 for every component on every layer.
    num_layers = len(model.get_layers())
    return Parameters(
        direction_index=None,
        weight_distributions={
            component: WeightDistribution(
                max_weight=1.0,
                max_weight_position=0.0,
                min_weight=1.0,
                min_weight_distance=float(num_layers),
            )
            for component in model.get_modifiable_components(
                include_fused_experts=include_fused_experts
            )
        },
    )


def reference_delta(
    W: Tensor,
    v: Tensor,
    weight: float,
    row_normalization: RowNormalization,
    r: int,
) -> Tensor:
    """
    The delta that Abliteration.modify_model computes for a single (out, in) matrix,
    with an exact (not randomized) truncated SVD for "full" row normalization.
    """
    W = W.to(torch.float64)
    v = v.to(torch.float64)
    W_org = W
    if row_normalization != RowNormalization.NONE:
        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
        W = F.normalize(W, p=2, dim=1)
    lora_A = (v @ W).view(1, -1)
    lora_B = (-weight * v).view(-1, 1)
    if row_normalization == RowNormalization.NONE:
        return lora_B @ lora_A
    if row_normalization == RowNormalization.PRE:
        return (W_row_norms * lora_B) @ lora_A
    W = F.normalize(W + lora_B @ lora_A, p=2, dim=1) * W_row_norms - W_org
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    return U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]


def fused_delta(module: Any) -> Tensor:
    # The ParamWrapper's delta, as (experts, out, in).
    delta = module.get_delta_weight("default")
    if getattr(module.get_base_layer(), "is_transposed", False):
        delta = delta.transpose(1, 2)
    return delta


class FusedExpertsTests(unittest.TestCase):
    builders: ClassVar = {"qwen3_moe": tiny_qwen3_moe, "qwen4": tiny_qwen4}

    def setUp(self) -> None:
        torch.manual_seed(2)
        self.input_ids = torch.randint(2, 128, (2, 9))

    def logits(self, model: nn.Module) -> Tensor:
        with torch.no_grad():
            return model(input_ids=self.input_ids).logits

    def test_detection(self) -> None:
        for name, build in self.builders.items():
            with self.subTest(model=name):
                model = make_model(build())
                num_layers = len(model.get_layers())
                for layer_index in range(num_layers):
                    fused = model.get_fused_experts(layer_index)
                    self.assertEqual(len(fused), 1)
                    self.assertEqual(
                        tuple(fused_experts_weight(fused[0]).shape), (6, 32, 16)
                    )
                    # Fused experts are never passed to code that expects nn.Linear.
                    for modules in model.get_layer_modules(layer_index).values():
                        self.assertFalse(any(is_fused_experts(m) for m in modules))
                self.assertNotIn(
                    FUSED_EXPERTS_COMPONENT, model.get_modifiable_components()
                )
                self.assertIn(
                    FUSED_EXPERTS_COMPONENT,
                    model.get_modifiable_components(include_fused_experts=True),
                )

    def test_delta_matches_per_matrix_reference(self) -> None:
        for name, build in self.builders.items():
            for row_normalization in RowNormalization:
                with self.subTest(model=name, row_normalization=row_normalization):
                    model = make_model(build())
                    abliteration = make_abliteration(model, row_normalization)
                    ctx = cast(Any, SimpleNamespace(get_model=lambda: model))
                    abliteration.modify_model(
                        ctx, uniform_parameters(model, include_fused_experts=True)
                    )
                    r = model.peft_config.r
                    for layer_index in range(len(model.get_layers())):
                        (module,) = model.get_fused_experts(layer_index)
                        delta = fused_delta(module)
                        W_all = fused_experts_weight(module)
                        v = abliteration.residual_directions[layer_index + 1]
                        for expert in range(W_all.shape[0]):
                            expected = reference_delta(
                                W_all[expert], v, 1.0, row_normalization, r
                            )
                            error = (delta[expert].double() - expected).norm()
                            self.assertLess(
                                error.item(),
                                1e-4 * max(1.0, expected.norm().item()),
                                msg=f"layer {layer_index} expert {expert}",
                            )

    def test_forward_matches_edited_weights(self) -> None:
        for name, build in self.builders.items():
            for row_normalization in RowNormalization:
                with self.subTest(model=name, row_normalization=row_normalization):
                    original = build()
                    model = make_model(copy.deepcopy(original))
                    abliteration = make_abliteration(model, row_normalization)
                    ctx = cast(Any, SimpleNamespace(get_model=lambda: model))
                    abliteration.modify_model(
                        ctx, uniform_parameters(model, include_fused_experts=True)
                    )

                    # Reference: the original model with the same edit written into
                    # every weight by hand (attention, shared expert and routed experts).
                    edited = copy.deepcopy(original)
                    edited_params = dict(edited.named_parameters())
                    for full_name, module in model.model.named_modules():
                        if not hasattr(module, "get_delta_weight") or not hasattr(
                            module, "lora_A"
                        ):
                            continue
                        prefix = full_name.removeprefix("base_model.model.")
                        if is_fused_experts(module):
                            key = f"{prefix}.down_proj"
                            delta = module.get_delta_weight("default")
                        else:
                            key = f"{prefix}.weight"
                            delta = module.get_delta_weight("default")
                        with torch.no_grad():
                            edited_params[key].add_(delta)

                    modified_logits = self.logits(model.model)
                    self.assertTrue(
                        torch.allclose(
                            modified_logits, self.logits(edited), atol=1e-4, rtol=1e-4
                        )
                    )
                    # The edit must actually change the model.
                    self.assertFalse(
                        torch.allclose(
                            modified_logits, self.logits(original), atol=1e-3
                        )
                    )

    def test_reset_restores_original(self) -> None:
        for name, build in self.builders.items():
            with self.subTest(model=name):
                original = build()
                model = make_model(copy.deepcopy(original))
                abliteration = make_abliteration(model, RowNormalization.FULL)
                ctx = cast(Any, SimpleNamespace(get_model=lambda: model))
                abliteration.modify_model(
                    ctx, uniform_parameters(model, include_fused_experts=True)
                )
                abliteration.reset_model(ctx)
                self.assertTrue(
                    torch.allclose(self.logits(model.model), self.logits(original))
                )

    def test_merge_keeps_parameter_names(self) -> None:
        for name, build in self.builders.items():
            with self.subTest(model=name):
                original = build()
                model = make_model(copy.deepcopy(original))
                abliteration = make_abliteration(model, RowNormalization.FULL)
                ctx = cast(Any, SimpleNamespace(get_model=lambda: model))
                abliteration.modify_model(
                    ctx, uniform_parameters(model, include_fused_experts=True)
                )
                deltas = {
                    layer_index: cast(Any, model.get_fused_experts(layer_index)[0])
                    .get_delta_weight("default")
                    .clone()
                    for layer_index in range(len(model.get_layers()))
                }
                expected_logits = self.logits(model.model)

                merged = model.get_merged_model()
                merged_state = merged.state_dict()
                self.assertEqual(
                    sorted(merged_state.keys()), sorted(original.state_dict().keys())
                )
                for layer_index, delta in deltas.items():
                    key = f"model.layers.{layer_index}.mlp.experts.down_proj"
                    self.assertTrue(
                        torch.allclose(
                            merged_state[key], original.state_dict()[key] + delta
                        )
                    )
                self.assertTrue(
                    torch.allclose(
                        self.logits(merged), expected_logits, atol=1e-4, rtol=1e-4
                    )
                )

    def test_disabled_leaves_fused_experts_unwrapped(self) -> None:
        model = make_model(tiny_qwen4())
        abliteration = make_abliteration(
            model, RowNormalization.FULL, modify_fused_experts=False
        )
        self.assertFalse(getattr(model.peft_config, "target_parameters", None))
        for layer_index in range(len(model.get_layers())):
            (module,) = model.get_fused_experts(layer_index)
            self.assertFalse(hasattr(module, "lora_A"))
        ctx = cast(Any, SimpleNamespace(get_model=lambda: model))
        # Parameters without the fused component, as from a run without fused experts.
        abliteration.modify_model(
            ctx, uniform_parameters(model, include_fused_experts=False)
        )

    def test_transposed_layout(self) -> None:
        # Implementations with is_transposed=True store (experts, in, out).
        class Experts(nn.Module):
            is_transposed = True

            def __init__(self) -> None:
                super().__init__()
                self.down_proj = nn.Parameter(torch.randn(5, 16, 32))

            def forward(self, x: Tensor) -> Tensor:
                return torch.einsum("ei,eio->eo", x, self.down_proj)

        class Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.experts = Experts()

            def forward(self, x: Tensor) -> Tensor:
                return self.experts(x)

        for row_normalization in RowNormalization:
            with self.subTest(row_normalization=row_normalization):
                model = make_model(tiny_qwen3_moe())
                abliteration = make_abliteration(model, row_normalization)
                r = abliteration.lora_rank

                torch.manual_seed(3)
                wrapper = Wrapper()
                original_weight = wrapper.experts.down_proj.detach().clone()
                inject_adapter_in_model(
                    LoraConfig(
                        r=r,
                        lora_alpha=r,
                        target_modules=[],
                        target_parameters=["experts.down_proj"],
                    ),
                    wrapper,
                )
                module = wrapper.experts
                self.assertTrue(is_fused_experts(module))
                self.assertEqual(tuple(fused_experts_weight(module).shape), (5, 32, 16))

                v = F.normalize(torch.randn(32), p=2, dim=0)
                abliteration._abliterate_fused_experts(module, v, 0.7, r)
                delta = fused_delta(module)
                for expert in range(5):
                    expected = reference_delta(
                        original_weight[expert].T, v, 0.7, row_normalization, r
                    )
                    self.assertLess(
                        (delta[expert].double() - expected).norm().item(),
                        1e-4 * max(1.0, expected.norm().item()),
                    )

                # The forward pass applies the delta in the stored orientation.
                x = torch.randn(5, 16)
                with torch.no_grad():
                    out = wrapper(x)
                    expected_out = torch.einsum(
                        "ei,eio->eo",
                        x,
                        original_weight + cast(Any, module).get_delta_weight("default"),
                    )
                self.assertTrue(torch.allclose(out, expected_out, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
