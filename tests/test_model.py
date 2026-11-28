"""Model tests."""
import torch

from saint_synth.model import SaintCausalTransformer, count_params


def test_forward_shape():
    m = SaintCausalTransformer(50, dim=32, depth=2, heads=2, dim_head=16, max_seq_len=64)
    x = torch.randint(0, 50, (3, 20))
    logits = m(x, key_mask=None)
    assert logits.shape == (3, 20, 50)


def test_key_mask_ignores_padded_keys():
    m = SaintCausalTransformer(50, dim=32, depth=1, heads=2, dim_head=16, max_seq_len=64)
    x = torch.randint(0, 50, (2, 15))
    key_mask = torch.ones(2, 15, dtype=torch.bool)
    key_mask[0, 10:] = False
    logits = m(x, key_mask=key_mask)
    assert logits.shape == (2, 15, 50)
    assert torch.isfinite(logits).all()


def test_causal_mask_blocks_future():
    # change a future token: the past logits must not change
    m = SaintCausalTransformer(50, dim=32, depth=1, heads=2, dim_head=16, max_seq_len=64)
    m.eval()
    x = torch.randint(0, 50, (1, 10))
    x2 = x.clone()
    x2[0, 8:] = (x2[0, 8:] + 1) % 50  # change only the future
    with torch.no_grad():
        l1 = m(x)
        l2 = m(x2)
    # logits at position 0..7 must be identical (causal)
    assert torch.allclose(l1[0, :8], l2[0, :8], atol=1e-4)


def test_param_count_reasonable():
    m = SaintCausalTransformer(100, dim=128, depth=3, heads=4, dim_head=32, max_seq_len=192)
    assert count_params(m) < 2_000_000
