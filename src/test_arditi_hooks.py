"""CPU check of the intervention hooks in arditi.py on a tiny random Qwen2-VL (no weights, no data needed).

    python test_arditi_hooks.py      # needs torch + transformers (not in the Mac .venv; see local/test_hooks.sh)

Checks, on a text row and on a video row (so the visual embeddings are covered):
  1. ablate: the residual stream has no component along r_hat at hidden_states[1 .. n-1] (every write is projected out)
  2. no-op: with kind 'none' the logits equal the plain forward pass
  3. add: hidden_states[k] moves by exactly v at every position and hidden_states[k-1] is untouched
  4. hooks removed after the context exits
"""
import sys
from pathlib import Path

import torch
from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arditi import Parts, check_hits, intervene  # noqa: E402

torch.manual_seed(0)
cfg = Qwen2VLConfig(
    text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                     vocab_size=300, max_position_embeddings=256, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]}),
    vision_config=dict(depth=1, embed_dim=32, hidden_size=64, num_heads=2, mlp_ratio=2, patch_size=14, temporal_patch_size=2, spatial_merge_size=2, in_channels=3),
    image_token_id=290, video_token_id=291, vision_start_token_id=292, vision_end_token_id=293,
)
model = Qwen2VLForConditionalGeneration(cfg).eval()
parts = Parts(model)
n = parts.n_layers
print("layers", n)

text = {"input_ids": torch.randint(0, 280, (2, 7))}
# one video: grid t=2 h=4 w=4 -> 2*4*4 = 32 patches of 3*2*14*14 values, merged 2x2 -> 8 visual tokens
vid_ids = torch.cat([torch.randint(0, 280, (1, 3)), torch.tensor([[292]]), torch.full((1, 8), 291), torch.tensor([[293]]), torch.randint(0, 280, (1, 4))], dim=1)
video = {"input_ids": vid_ids, "attention_mask": torch.ones_like(vid_ids), "pixel_values_videos": torch.randn(32, 3 * 2 * 14 * 14), "video_grid_thw": torch.tensor([[2, 4, 4]]),
         "mm_token_type_ids": (vid_ids == 291).long() * 2}
d = 64
r = torch.randn(d)
r_hat = r / r.norm()
ok = True


def hs(inputs):
    with torch.no_grad():
        return model(**inputs, output_hidden_states=True)


def layer_out(inputs, idx):
    """Output of decoder layer idx as seen by a hook registered NOW (after any intervention hooks, so it sees their edit)."""
    box = {}
    h = parts.layers[idx].register_forward_hook(lambda m, a, o: box.__setitem__("o", (o[0] if isinstance(o, tuple) else o).detach().clone()))
    try:
        with torch.no_grad():
            model(**inputs)
    finally:
        h.remove()
    return box["o"]


for label, inputs in (("text", text), ("video", video)):
    base = hs(inputs)
    with intervene(parts, "none") as h:
        none = hs(inputs)
    same = torch.allclose(base.logits, none.logits)
    with intervene(parts, "ablate", r_hat) as hits:
        abl = hs(inputs)
    check_hits("ablate", hits, n)
    comp = max(float((abl.hidden_states[i] @ r_hat).abs().max()) for i in range(1, n))
    comp_base = max(float((base.hidden_states[i] @ r_hat).abs().max()) for i in range(1, n))
    k = 2
    v = torch.randn(d)
    base_out, base_prev = layer_out(inputs, k - 1), layer_out(inputs, k - 2)
    with intervene(parts, "add", v, k) as hits:
        add_out, add_prev = layer_out(inputs, k - 1), layer_out(inputs, k - 2)
        add = hs(inputs)
    check_hits("add", hits, n)
    shift = (add_out - base_out) - v
    untouched = torch.allclose(add_prev, base_prev)
    changed = not torch.allclose(add.logits, base.logits)
    after = hs(inputs)
    removed = torch.allclose(after.logits, base.logits)
    print(f"[{label}] no-op equal {same} | ablate max |component along r_hat| {comp:.2e} (baseline {comp_base:.2e}) "
          f"| add residual {float(shift.abs().max()):.2e}, layer k-1 untouched {untouched} | hooks removed {removed} | add changes logits {changed}")
    ok &= same and comp < 1e-4 and float(shift.abs().max()) < 1e-4 and untouched and removed and changed and comp_base > 1e-2
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
