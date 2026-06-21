import sys, numpy as np, torch
from functools import partial
import torch.nn as nn
sys.path.insert(0, "/tmp/Neuro-JEPA/src")
from neurojepa.models.attentive_pooler import AttentivePooler

torch.manual_seed(3)
pool = AttentivePooler(num_queries=1, embed_dim=24, num_heads=2, mlp_ratio=4.0, depth=1,
                       norm_layer=partial(nn.LayerNorm, eps=1e-6), qkv_bias=True,
                       complete_block=True).eval()
with torch.no_grad():
    for p in pool.parameters():
        p.copy_(torch.randn_like(p) * 0.05)

x = torch.randn(1, 12, 24)
with torch.no_grad():
    out = pool(x)   # [1, 1, 24]
print("pooler out", out.shape)

d = "/tmp/njpa_ref"
def sb(n, t):
    a = t.detach().cpu().contiguous().numpy().astype(np.float32)
    a.tofile(f"{d}/{n}.bin"); return list(a.shape)
sb("pool_x", x); sb("pool_out", out)
# Save state_dict under a `pooler.` prefix to match the rlx faithful pooler keys.
for k, v in pool.state_dict().items():
    sb("ow_pooler__" + k.replace(".", "__"), v)
print("pooler keys:", list(pool.state_dict().keys()))
