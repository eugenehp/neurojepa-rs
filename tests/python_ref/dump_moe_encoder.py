import sys, numpy as np, torch
from functools import partial
from types import SimpleNamespace
import torch.nn as nn
sys.path.insert(0, "/tmp/Neuro-JEPA/src")
from neurojepa.models.vision_transformer import VisionTransformer

torch.manual_seed(7)
moe_params = SimpleNamespace(dim=24, n_shared_experts=2, n_routed_experts=4,
                             n_activated_experts=2, moe_inter_dim=16,
                             score_func="softmax", route_scale=4.0,
                             moe_layer_indices=[1])
cfg = dict(img_size=(24, 36, 24), patch_size=(12, 12, 12), in_chans=1, embed_dim=24,
           depth=2, num_heads=2, mlp_ratio=4.0, qkv_bias=True,
           norm_layer=partial(nn.LayerNorm, eps=1e-6), use_rope=True, use_moe=True,
           moe_params=moe_params, use_silu=False, uniform_power=True,
           handle_nonsquare_inputs=True)
m = VisionTransformer(**cfg).eval()
with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.randn_like(p) * 0.05)
    m.blocks[1].mlp.gate.bias.copy_(torch.randn(4) * 0.2)  # exercise bias routing

x = torch.randn(1, 1, 24, 36, 24)
with torch.no_grad():
    out, _ = m(x)
print("moe-encoder out", out.shape)

d = "/tmp/njpa_ref"
def sb(n, t):
    a = t.detach().cpu().contiguous().numpy().astype(np.float32)
    a.tofile(f"{d}/{n}.bin"); return list(a.shape)
sb("moeenc_input", x)
sb("moeenc_out", out)
for k, v in m.state_dict().items():
    sb("me_" + k.replace(".", "__"), v)
print("moe layer keys:", [k for k in m.state_dict() if "blocks.1.mlp" in k][:4])
