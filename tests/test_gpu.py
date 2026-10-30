import pytest
import torch

from myst.model import MystConfig, MystForCausalLM


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flash_attention_2_forward():
    pytest.importorskip("flash_attn")
    config = MystConfig.tiny()
    model = MystForCausalLM(config, attn_backend="flash_attention_2").to("cuda", torch.bfloat16)
    ids = torch.randint(8, config.vocab_size, (1, 16), device="cuda")
    output = model(ids, labels=ids)
    assert torch.isfinite(output.loss)
    output.loss.backward()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sdpa_cuda_forward():
    config = MystConfig.tiny()
    model = MystForCausalLM(config).to("cuda", torch.bfloat16)
    ids = torch.randint(8, config.vocab_size, (2, 16), device="cuda")
    output = model(ids, labels=ids)
    assert torch.isfinite(output.loss)
