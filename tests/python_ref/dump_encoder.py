import sys, json, struct
sys.path.insert(0, "/tmp/Neuro-JEPA/src")
import numpy as np, torch
from functools import partial
import torch.nn as nn
from neurojepa.models.vision_transformer import VisionTransformer

torch.manual_seed(0)
# Tiny non-square config: grid (Hp,Wp,Dp) = (2,3,2) = 12 tokens, embed 24, heads 2, 2 blocks.
cfg = dict(img_size=(24,36,24), patch_size=(12,12,12), in_chans=1, embed_dim=24,
           depth=2, num_heads=2, mlp_ratio=4.0, qkv_bias=True,
           norm_layer=partial(nn.LayerNorm, eps=1e-6), use_rope=True, use_moe=False,
           use_silu=False, uniform_power=True, handle_nonsquare_inputs=True)
m = VisionTransformer(**cfg).eval()

# random (non-default) weights so the test is meaningful
with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.randn_like(p) * 0.05)

x = torch.randn(1,1,24,36,24)
with torch.no_grad():
    out,_ = m(x)            # [1, 12, 24]
print("encoder out", out.shape)

d = "/tmp/njpa_ref"
def save_bin(name, t):
    a = t.detach().cpu().contiguous().numpy().astype(np.float32)
    a.tofile(f"{d}/{name}.bin"); return list(a.shape)

shapes = {}
shapes["input"] = save_bin("input", x)
shapes["enc_out"] = save_bin("enc_out", out)
sd = {}
for k,v in m.state_dict().items():
    sd[k] = save_bin("w_"+k.replace(".","__"), v)
meta = dict(cfg={k:(list(v) if isinstance(v,tuple) else v) for k,v in cfg.items() if k!="norm_layer"},
            shapes=shapes, weights=sd)
json.dump(meta, open(f"{d}/meta.json","w"), indent=1, default=str)
print("weights:", len(sd))
for k in sorted(sd): print(" ", k, sd[k])

from safetensors.torch import save_file
save_file({k: v.contiguous() for k,v in m.state_dict().items()}, f"{d}/encoder.safetensors")
print("wrote encoder.safetensors")
