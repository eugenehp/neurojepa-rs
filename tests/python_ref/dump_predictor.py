import sys, numpy as np, torch
from functools import partial
import torch.nn as nn
sys.path.insert(0, "/tmp/Neuro-JEPA/src")
from neurojepa.models.predictor import VisionTransformerPredictor
torch.manual_seed(2)
P = VisionTransformerPredictor(img_size=(24,36,24), patch_size=(12,12,12), embed_dim=24,
        predictor_embed_dim=24, depth=2, num_heads=2, mlp_ratio=4.0, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), use_mask_tokens=True, num_mask_tokens=1,
        zero_init_mask_tokens=False, use_rope=True, uniform_power=True).eval()
with torch.no_grad():
    for p in P.parameters(): p.copy_(torch.randn_like(p)*0.05)

masks_x = torch.tensor([[0,2,4,6,8]])
masks_y = torch.tensor([[1,3,5,7,9,11]])
x = torch.randn(1, masks_x.shape[1], 24)   # context tokens
with torch.no_grad():
    out = P(x, masks_x, masks_y, mask_index=0)   # [1, 6, 24]
target = torch.randn(1, masks_y.shape[1], 24)
loss = (torch.abs(out - target)).mean(dim=-1).mean()   # L1, loss_exp=1
print("pred out", out.shape, "loss", float(loss))

d="/tmp/njpa_ref"
def sb(n,t): a=t.detach().cpu().contiguous().numpy().astype(np.float32); a.tofile(f"{d}/{n}.bin"); return list(a.shape)
sb("pred_x", x); sb("pred_out", out); sb("loss_target", target)
np.array([float(loss)],dtype=np.float32).tofile(f"{d}/loss_value.bin")
for k,v in P.state_dict().items(): sb("pw_"+k.replace(".","__"), v)
print("pred keys sample:", [k for k in P.state_dict()][:6])

from safetensors.torch import save_file
save_file({k: v.contiguous() for k,v in P.state_dict().items()}, f"{d}/predictor.safetensors")
print("wrote predictor.safetensors")
