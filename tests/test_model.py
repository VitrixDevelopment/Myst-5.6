from dataclasses import replace

import pytest
import torch

from myst.model import MystConfig, MystForCausalLM
from myst.model.checkpoint import load_checkpoint, save_checkpoint
from myst.tokenizer import MystTokenizer


def test_1b_parameter_count_without_allocating():
    with torch.device("meta"):
        model = MystForCausalLM(MystConfig())
    assert model.parameter_count() == 998_344_704


def test_forward_backward_and_tied_embeddings():
    model = MystForCausalLM(MystConfig.tiny())
    assert model.lm_head.weight is model.model.embed_tokens.weight
    ids = torch.randint(8, 512, (2, 12))
    output = model(ids, labels=ids)
    assert output.logits.shape == (2, 12, 512)
    assert torch.isfinite(output.loss)
    expected = torch.nn.functional.cross_entropy(
        output.logits[:, :-1].float().flatten(0, 1), ids[:, 1:].flatten(),
    )
    assert torch.allclose(output.loss, expected)
    output.loss.backward()
    assert model.model.embed_tokens.weight.grad is not None


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = MystForCausalLM(MystConfig.tiny()).eval()
    ids = torch.randint(8, 512, (1, 12))
    with torch.no_grad():
        full = model(ids).logits
        prefill = model(ids[:, :8], use_cache=True)
        step = model(ids[:, 8:9], past_key_values=prefill.past_key_values, use_cache=True)
    assert torch.allclose(full[:, 8:9], step.logits, atol=1e-5, rtol=1e-5)


def test_padding_mask_shapes():
    model = MystForCausalLM(MystConfig.tiny())
    ids = torch.randint(8, 512, (2, 10))
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    output = model(ids, attention_mask=mask, labels=ids)
    assert torch.isfinite(output.loss)


def test_gradient_checkpointing():
    model = MystForCausalLM(MystConfig.tiny())
    model.enable_gradient_checkpointing()
    ids = torch.randint(8, 512, (1, 16))
    loss = model(ids, labels=ids).loss
    loss.backward()
    assert model.model.layers[0].mlp.up_proj.weight.grad is not None


def test_checkpoint_roundtrip(tmp_path):
    tokenizer = MystTokenizer.train(["hello world", "def add(a,b): return a+b"], 512, show_progress=False)
    model = MystForCausalLM(replace(MystConfig.tiny(), vocab_size=tokenizer.vocab_size))
    save_checkpoint(tmp_path, model, tokenizer, {"status": "untrained"})
    loaded, _, manifest = load_checkpoint(tmp_path)
    assert manifest["status"] == "untrained"
    ids = torch.randint(8, tokenizer.vocab_size, (1, 8))
    with torch.no_grad():
        assert torch.allclose(model(ids).logits, loaded(ids).logits)


def test_flash_backend_fails_loudly_without_cuda():
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    with pytest.raises(RuntimeError, match="FlashAttention-2"):
        MystForCausalLM(MystConfig.tiny(), attn_backend="flash_attention_2")


def test_cached_explicit_masks_match_unmasked_multistep_decode():
    torch.manual_seed(4)
    model = MystForCausalLM(MystConfig.tiny()).eval()
    ids = torch.randint(8, 512, (1, 12))
    with torch.no_grad():
        expected = model(ids).logits
        baseline = model(ids[:, :8], use_cache=True)
        full_mask = model(ids[:, :8], attention_mask=torch.ones_like(ids[:, :8]), use_cache=True)
        current_mask = model(ids[:, :8], attention_mask=torch.ones_like(ids[:, :8]), use_cache=True)
        for index in range(8, 12):
            token = ids[:, index:index + 1]
            baseline = model(token, past_key_values=baseline.past_key_values, use_cache=True)
            full = torch.ones((1, index + 1), dtype=torch.long)
            full_mask = model(token, attention_mask=full, past_key_values=full_mask.past_key_values, use_cache=True)
            current_mask = model(token, attention_mask=torch.ones_like(token),
                                 past_key_values=current_mask.past_key_values, use_cache=True)
            assert torch.allclose(expected[:, index:index + 1], baseline.logits, atol=1e-5, rtol=1e-5)
            assert torch.allclose(baseline.logits, full_mask.logits, atol=1e-5, rtol=1e-5)
            assert torch.allclose(baseline.logits, current_mask.logits, atol=1e-5, rtol=1e-5)


def test_cached_padding_is_rejected_instead_of_silently_misaligned():
    model = MystForCausalLM(MystConfig.tiny()).eval()
    ids = torch.randint(8, 512, (1, 4))
    with torch.no_grad():
        cached = model(ids, use_cache=True)
        with pytest.raises(ValueError, match="unpadded"):
            model(ids[:, :1], attention_mask=torch.zeros_like(ids[:, :1]),
                  past_key_values=cached.past_key_values, use_cache=True)


@pytest.mark.parametrize("changes", [
    {"num_attention_heads": 0},
    {"num_key_value_heads": 0},
    {"hidden_size": 63},
    {"hidden_size": 62, "num_attention_heads": 2, "num_key_value_heads": 2},
    {"eos_token_id": 999999},
    {"vocab_size": 4},
    {"rms_norm_eps": float("nan")},
    {"rope_theta": 0},
])
def test_invalid_configs_fail_at_construction(changes):
    with pytest.raises(ValueError):
        MystConfig(**{**MystConfig.tiny().to_dict(), **changes})
