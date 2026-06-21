import sys, numpy as np, torch
sys.path.insert(0, "/tmp/Neuro-JEPA/src")
from neurojepa.models.utils.moe import MoE
torch.manual_seed(1)
dim, n_shared, n_routed, n_act, inter = 24, 2, 4, 2, 16
m = MoE(dim=dim, n_shared_experts=n_shared, n_routed_experts=n_routed,
        n_activated_experts=n_act, moe_inter_dim=inter,
        score_func="softmax", route_scale=4.0).eval()
with torch.no_grad():
    for p in m.parameters(): p.copy_(torch.randn_like(p)*0.1)
    m.gate.bias.copy_(torch.randn(n_routed)*0.2)   # exercise bias-based selection
x = torch.randn(10, dim)
with torch.no_grad():
    y, scores = m(x)
d="/tmp/njpa_ref"
def sb(n,t): a=t.detach().cpu().contiguous().numpy().astype(np.float32); a.tofile(f"{d}/{n}.bin"); return list(a.shape)
sb("moe_x", x); sb("moe_out", y)
for k,v in m.state_dict().items(): sb("mw_"+k.replace(".","__"), v)
print("moe out", y.shape, "keys", list(m.state_dict().keys()))
