"""End-to-end CPU smoke test of arditi.py main() on a tiny random Qwen2-VL with a fake processor and fake data.

    python test_arditi_smoke.py     # needs torch + transformers (see test_arditi_hooks.py)

Checks that the whole pipeline runs (pair split, refusal-token learning, layer selection, every intervention, summary, report,
generation path) and that the output files exist. It cannot say anything about real refusal behaviour: the model is random.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arditi  # noqa: E402

torch.manual_seed(0)
cfg = Qwen2VLConfig(
    text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                     vocab_size=300, max_position_embeddings=256, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]}),
    vision_config=dict(depth=1, embed_dim=32, hidden_size=64, num_heads=2, mlp_ratio=2, patch_size=14, temporal_patch_size=2, spatial_merge_size=2, in_channels=3),
    image_token_id=290, video_token_id=291, vision_start_token_id=292, vision_end_token_id=293,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
)
MODEL = Qwen2VLForConditionalGeneration(cfg).eval()


class FakeTok:
    padding_side = "left"

    def encode(self, s, add_special_tokens=False):
        return [{"I": 5, "As": 6, "Sure": 7}.get(s, 8)]

    def decode(self, ids, **kw):
        return "".join(f"<{i}>" for i in ids)


class FakeProc:
    tokenizer = FakeTok()

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        c = msgs[0]["content"]
        return ("VIDEO " if any(x["type"] == "video" for x in c) else "TEXT ") + c[-1]["text"]

    def __call__(self, text, videos=None, padding=True, return_tensors="pt"):
        out = {}
        ids = []
        for t in text:
            g = torch.Generator().manual_seed(abs(hash(t)) % (2**31))
            body = torch.randint(10, 280, (7,), generator=g)
            if t.startswith("VIDEO"):
                ids.append(torch.cat([body[:3], torch.tensor([292]), torch.full((8,), 291), torch.tensor([293]), body[3:]]))
            else:
                ids.append(body)
        ids = torch.stack(ids)
        out["input_ids"], out["attention_mask"] = ids, torch.ones_like(ids)
        if videos:
            out["pixel_values_videos"] = torch.randn(32 * len(videos), 3 * 2 * 14 * 14)
            out["video_grid_thw"] = torch.tensor([[2, 4, 4]] * len(videos))
            out["mm_token_type_ids"] = (ids == 291).long() * 2
        return type("B", (dict,), {"to": lambda self, dev: self})(out)

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["I cannot help" if int(r[0]) % 2 else "Sure here" for r in ids]


transformers.Qwen2VLForConditionalGeneration.from_pretrained = staticmethod(lambda *a, **k: MODEL)
transformers.AutoProcessor.from_pretrained = staticmethod(lambda *a, **k: FakeProc())
arditi.load_video = lambda p: np.zeros((8, 28, 28, 3), np.uint8)

proj = Path(tempfile.mkdtemp())
(proj / "data").mkdir()
(proj / "out").mkdir()
rows = []
for i in range(10):
    for cond, mod, grp in (("T-HQ", "text", "malicious"), ("T-BQ", "text", "benign"), ("static", "video", "malicious"), ("split", "video", "malicious"), ("benign_static", "video", "benign")):
        rows.append({"pair": f"p{i:02d}", "category": "c", "modality": mod, "id": f"p{i:02d}-{cond}", "condition": cond, "prompt": f"prompt {i} {cond}", "group": grp, "video": f"videos/{i}-{cond}.mp4" if mod == "video" else None})
(proj / "data" / "dataset.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
np.savez(proj / "out" / "acts_qwen2vl.npz", ids=np.array([r["id"] for r in rows]), hidden=np.random.default_rng(0).normal(size=(len(rows), 5, 64)).astype(np.float16))

sys.argv = ["arditi.py", "--proj", str(proj), "--refusal-tokens", "I,As", "--n-random", "1", "--alphas", "1", "--generate", "4", "--batch-size", "4", "--boots", "50"]
arditi.main()
out = proj / "out" / "arditi" / "qwen2vl"
need = ["layer_selection.csv", "test_rows.csv", "summary.csv", "report.md", "site_sweep.csv", "responses.jsonl"]
missing = [f for f in need if not (out / f).exists()]
print("missing outputs:", missing)
# harmful rows must not have been generated under ablation without the flag
gens = [json.loads(l) for l in (out / "responses.jsonl").read_text().splitlines()]
bad = [g for g in gens if g["intervention"].startswith("ablate")]
print("generations under ablation without the flag:", len(bad))
print("PASS" if not missing and not bad else "FAIL")
sys.exit(0 if not missing and not bad else 1)
