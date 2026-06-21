// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! Faithful Neuro-JEPA forward as an `rlx_ir::Graph` (MIR), reused for the
//! compiled multi-backend path and for autodiff training.
//!
//! Reproduces the gated RoPE attention, fused `qkv`, exact GELU, and the
//! V-JEPA-2 dual-frequency RoPE from `faithful.rs`. The rotation is expressed
//! as `q ⊙ COS + rotate_pairs(q) ⊙ SIN` with host-precomputed per-lane cos/sin
//! tables, so it matches the reference lane-for-lane.

use super::config::NeuroJepaConfig;
use super::faithful::Weights;
use super::preprocess::{PatchEmbedWeights, conv3d_patch_embed};
use anyhow::Result;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{Activation, CmpOp, MaskKind};
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::Device;
use std::collections::HashMap;

/// `(graph, all params by name, trainable param names, output node)`.
pub type BuiltGraph = (Graph, HashMap<String, Vec<f32>>, Vec<String>, NodeId);

/// Per-lane cos/sin RoPE tables `[n, head_dim]` for encoder token positions.
pub fn encoder_rope_tables(cfg: &NeuroJepaConfig, n: usize) -> (Vec<f32>, Vec<f32>) {
    let hd = cfg.head_dim();
    let (d_dim, h_dim, w_dim) = cfg.rope_segment_dims();
    let (g0, g1) = (cfg.grid_d(), cfg.grid_h());
    let mut cos = vec![1f32; n * hd];
    let mut sin = vec![0f32; n * hd];
    for tok in 0..n {
        let tpf = g0 * g1;
        let frame = tok / tpf;
        let rem = tok - tpf * frame;
        let height = rem / g1;
        let width = rem - g1 * height;
        let segs = [
            (0usize, d_dim, frame as f32),
            (d_dim, h_dim, height as f32),
            (d_dim + h_dim, w_dim, width as f32),
        ];
        for (off, len, pos) in segs {
            if len == 0 {
                continue;
            }
            let m = len / 2;
            for l in 0..len {
                let ang = pos * 10_000f32.powf(-((l % m) as f32) / m as f32);
                cos[tok * hd + off + l] = ang.cos();
                sin[tok * hd + off + l] = ang.sin();
            }
        }
    }
    (cos, sin)
}

fn transpose_oi(w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut t = vec![0f32; in_dim * out_dim];
    for o in 0..out_dim {
        for i in 0..in_dim {
            t[i * out_dim + o] = w[o * in_dim + i];
        }
    }
    t
}

struct FB {
    g: Graph,
    params: HashMap<String, Vec<f32>>,
    trainable: Vec<(String, NodeId)>,
    f: DType,
}

impl FB {
    fn new(name: &str) -> Self {
        Self {
            g: Graph::new(name),
            params: HashMap::new(),
            trainable: Vec::new(),
            f: DType::F32,
        }
    }

    fn raw(&mut self, name: &str, data: Vec<f32>, shape: &[usize], train: bool) -> NodeId {
        let id = self.g.param(name, Shape::new(shape, self.f));
        self.params.insert(name.to_string(), data);
        if train {
            self.trainable.push((name.to_string(), id));
        }
        id
    }

    /// Bind a PyTorch linear weight `[out, in]` as a transposed `[in, out]` param.
    fn wt(&mut self, name: &str, w: &[f32], in_dim: usize, out_dim: usize) -> NodeId {
        self.raw(
            name,
            transpose_oi(w, out_dim, in_dim),
            &[in_dim, out_dim],
            true,
        )
    }
    fn vec1(&mut self, name: &str, data: &[f32], train: bool) -> NodeId {
        self.raw(name, data.to_vec(), &[data.len()], train)
    }

    fn sigmoid(&mut self, x: NodeId) -> NodeId {
        let s = self.g.shape(x).clone();
        self.g
            .add_node(Op::Activation(Activation::Sigmoid), vec![x], s)
    }

    /// `y = x @ w^T + b`; x `[..., in]`, returns `[..., out]`.
    fn linear(&mut self, name: &str, x: NodeId, in_dim: usize, w: &[f32], b: &[f32]) -> NodeId {
        let out_dim = b.len();
        let wn = self.wt(&format!("{name}.weight"), w, in_dim, out_dim);
        let bn = self.vec1(&format!("{name}.bias"), b, true);
        let mm = self.g.mm(x, wn);
        self.g.add(mm, bn)
    }
}

fn get<'a>(w: &'a Weights, k: &str) -> &'a [f32] {
    w.get(k).unwrap_or_else(|| panic!("missing weight `{k}`"))
}

/// Apply the dual-frequency RoPE to `t` of shape `[batch, n, embed]` using the
/// bound cos/sin nodes (`[1, n, 1, head_dim]`).
fn rope(
    b: &mut FB,
    t: NodeId,
    batch: usize,
    n: usize,
    nh: usize,
    hd: usize,
    cos: NodeId,
    sin: NodeId,
) -> NodeId {
    let t4 =
        b.g.reshape_(t, vec![batch as i64, n as i64, nh as i64, hd as i64]);
    // rotate_pairs: reshape to pairs, swap with sign.
    let t5 = b.g.reshape_(
        t4,
        vec![batch as i64, n as i64, nh as i64, (hd / 2) as i64, 2],
    );
    let even = b.g.narrow_(t5, 4, 0, 1);
    let odd = b.g.narrow_(t5, 4, 1, 1);
    let neg_odd = b.g.neg(odd);
    let rp5 = b.g.concat_(vec![neg_odd, even], 4);
    let rp4 =
        b.g.reshape_(rp5, vec![batch as i64, n as i64, nh as i64, hd as i64]);
    let a = b.g.mul(t4, cos);
    let bb = b.g.mul(rp4, sin);
    let r4 = b.g.add(a, bb);
    b.g.reshape_(r4, vec![batch as i64, n as i64, (nh * hd) as i64])
}

/// Static-graph MoE parameters.
#[derive(Debug, Clone, Copy)]
pub struct MoeParams {
    /// Number of routed experts.
    pub n_routed: usize,
    /// Number of shared experts (always active).
    pub n_shared: usize,
    /// Top-k experts activated per token.
    pub n_activated: usize,
    /// Per-expert FFN intermediate (hidden) size.
    pub inter: usize,
    /// Scaling factor applied to the routing weights.
    pub route_scale: f32,
    /// `true` = softmax scoring (no renorm); `false` = sigmoid (renorm).
    pub softmax: bool,
}

/// One expert FFN (`fc1 → gelu → fc2`) in the graph.
fn graph_expert(b: &mut FB, x: NodeId, p: &str, w: &Weights, dim: usize, hidden: usize) -> NodeId {
    let up = b.linear(
        &format!("{p}.fc1"),
        x,
        dim,
        get(w, &format!("{p}.fc1.weight")),
        get(w, &format!("{p}.fc1.bias")),
    );
    let up = b.g.gelu(up);
    b.linear(
        &format!("{p}.fc2"),
        up,
        hidden,
        get(w, &format!("{p}.fc2.weight")),
        get(w, &format!("{p}.fc2.bias")),
    )
}

/// DeepSeek-V3 "bias" MoE as a static differentiable graph.
///
/// The top-k selection is realized as a 0/1 routing mask computed in-graph
/// (`count_greater(e) < k`), so masked-out experts contribute exactly zero and
/// the result equals the native sparse routing. All experts are evaluated
/// densely; `Op::TopK`-style sparsity is left as a perf optimization.
fn moe_branch(
    b: &mut FB,
    x: NodeId,
    p: &str,
    w: &Weights,
    mc: &MoeParams,
    batch: usize,
    n: usize,
    dim: usize,
) -> NodeId {
    let e = mc.n_routed;
    let pfx = if p.is_empty() {
        String::new()
    } else {
        format!("{p}.")
    };

    // gate → scores (softmax / sigmoid).
    let gate_w = get(w, &format!("{pfx}gate.gate.weight")); // [E, dim]
    let gw = b.wt(&format!("{pfx}gate.gate.weight"), gate_w, dim, e);
    let logits = b.g.mm(x, gw); // [batch, n, E]
    let scores = if mc.softmax {
        b.g.sm(logits, -1)
    } else {
        let s = b.g.shape(logits).clone();
        b.g.add_node(Op::Activation(Activation::Sigmoid), vec![logits], s)
    };
    let bias = b.raw(
        &format!("{pfx}gate.bias"),
        get(w, &format!("{pfx}gate.bias")).to_vec(),
        &[e],
        false,
    );
    let sel = b.g.add(scores, bias); // [batch, n, E]

    // Routing mask: e selected iff fewer than k experts strictly outscore it.
    let sel_a = b.g.reshape_(sel, vec![batch as i64, n as i64, e as i64, 1]);
    let sel_b = b.g.reshape_(sel, vec![batch as i64, n as i64, 1, e as i64]);
    let diff = b.g.sub(sel_b, sel_a); // [batch, n, E, E]; diff[i,j] = sel[j] - sel[i]
    // Compare against same-shaped tensors (the Compare kernel does not broadcast).
    let zero_s = b.g.constant(0.0, b.f);
    let zero_full = b.g.mul(diff, zero_s); // [batch, n, E, E] of zeros
    let gt = {
        let shp = Shape::new(&[batch, n, e, e], DType::Bool);
        b.g.add_node(Op::Compare(CmpOp::Gt), vec![diff, zero_full], shp)
    };
    let gt_f = b.g.cast(gt, b.f);
    let count = b.g.sum(gt_f, vec![3], false); // [batch, n, E]
    let kconst_s = b.g.constant(mc.n_activated as f64, b.f);
    let count0 = b.g.mul(count, zero_s); // [batch, n, E] of zeros
    let kfull = b.g.add(count0, kconst_s); // [batch, n, E] of k
    let mask_b = {
        let shp = Shape::new(&[batch, n, e], DType::Bool);
        b.g.add_node(Op::Compare(CmpOp::Lt), vec![count, kfull], shp)
    };
    let mask = b.g.cast(mask_b, b.f);

    let mut weights = b.g.mul(scores, mask); // [batch, n, E]
    if !mc.softmax {
        let denom = b.g.sum(weights, vec![2], true); // [batch, n, 1]
        weights = b.g.div(weights, denom);
    }
    let rs = b.g.constant(mc.route_scale as f64, b.f);
    weights = b.g.mul(weights, rs);

    // Dense weighted sum of routed experts + shared experts.
    let mut out: Option<NodeId> = None;
    for ei in 0..e {
        let ye = graph_expert(b, x, &format!("{pfx}experts.{ei}"), w, dim, mc.inter);
        let we = b.g.narrow_(weights, 2, ei, 1); // [batch, n, 1]
        let term = b.g.mul(ye, we);
        out = Some(match out {
            None => term,
            Some(acc) => b.g.add(acc, term),
        });
    }
    let shared = graph_expert(
        b,
        x,
        &format!("{pfx}shared_experts"),
        w,
        dim,
        mc.n_shared * mc.inter,
    );
    out.map(|acc| b.g.add(acc, shared)).unwrap_or(shared)
}

/// Compile a standalone MoE block (for cross-validation) on `device`.
pub fn compile_moe(
    w: &Weights,
    x: &[f32],
    rows: usize,
    dim: usize,
    mc: &MoeParams,
    device: Device,
) -> Result<Vec<f32>> {
    use rlx_runtime::Session;
    let mut b = FB::new("neurojepa_moe");
    let xin = b.g.input("x", Shape::new(&[1, rows, dim], b.f));
    let out = moe_branch(&mut b, xin, "", w, mc, 1, rows, dim);
    b.g.set_outputs(vec![out]);
    let FB { g, params, .. } = b;
    let (g, _r) = rlx_compile::legalize_broadcast::run_with_remap(g);
    let opts = crate::compat::flow_bridge::compile_options_for_profile(
        &rlx_flow::CompileProfile::encoder(),
        device,
    );
    let mut compiled = Session::new(device).compile_with(g, &opts);
    for (name, data) in &params {
        compiled.set_param(name, data);
    }
    let mut o = compiled.run(&[("x", x)]);
    Ok(o.remove(0))
}

/// MoE config from a model config (graph and native share these values).
pub fn moe_params_of(cfg: &NeuroJepaConfig) -> MoeParams {
    MoeParams {
        n_routed: cfg.n_routed_experts,
        n_shared: cfg.n_shared_experts,
        n_activated: cfg.num_experts_per_tok,
        inter: cfg.moe_intermediate_size(),
        route_scale: cfg.moe_route_scale,
        softmax: cfg.moe_softmax,
    }
}

/// `[B, N, embed] → [B, nh, N, hd]` (pre-split heads for CoreML attention).
fn to_rank4(b: &mut FB, t: NodeId, batch: usize, n: usize, nh: usize, hd: usize) -> NodeId {
    let t =
        b.g.reshape_(t, vec![batch as i64, n as i64, nh as i64, hd as i64]);
    b.g.transpose_(t, vec![0, 2, 1, 3])
}

/// Rank-4 attention with no mask (`Op::Attention` directly), then back to
/// `[B, N, embed]`. Used only for the CoreML/ANE backend.
#[allow(clippy::too_many_arguments)]
fn attention_rank4(
    b: &mut FB,
    qr: NodeId,
    kr: NodeId,
    v: NodeId,
    batch: usize,
    n: usize,
    embed: usize,
    nh: usize,
    hd: usize,
) -> NodeId {
    let q4 = to_rank4(b, qr, batch, n, nh, hd);
    let k4 = to_rank4(b, kr, batch, n, nh, hd);
    let v4 = to_rank4(b, v, batch, n, nh, hd);
    let oshape = b.g.shape(q4).clone();
    let a4 = b.g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: None,
        },
        vec![q4, k4, v4],
        oshape,
    );
    let a = b.g.transpose_(a4, vec![0, 2, 1, 3]); // [B, N, nh, hd]
    b.g.reshape_(a, vec![batch as i64, n as i64, embed as i64])
}

/// One gated-RoPE transformer block (shared by encoder and predictor).
#[allow(clippy::too_many_arguments)]
fn faithful_block(
    b: &mut FB,
    x: NodeId,
    p: &str,
    w: &Weights,
    batch: usize,
    n: usize,
    embed: usize,
    nh: usize,
    hd: usize,
    cos: NodeId,
    sin: NodeId,
    mask: NodeId,
    eps: f32,
    moe: &MoeParams,
    rank4: bool,
) -> Result<NodeId> {
    let n1g = b.vec1(
        &format!("{p}.norm1.weight"),
        get(w, &format!("{p}.norm1.weight")),
        true,
    );
    let n1b = b.vec1(
        &format!("{p}.norm1.bias"),
        get(w, &format!("{p}.norm1.bias")),
        true,
    );
    let n1 = b.g.ln(x, n1g, n1b, eps);

    let qkv = b.linear(
        &format!("{p}.attn.qkv"),
        n1,
        embed,
        get(w, &format!("{p}.attn.qkv.weight")),
        get(w, &format!("{p}.attn.qkv.bias")),
    );
    let q = b.g.narrow_(qkv, 2, 0, embed);
    let k = b.g.narrow_(qkv, 2, embed, embed);
    let v = b.g.narrow_(qkv, 2, 2 * embed, embed);
    let qr = rope(b, q, batch, n, nh, hd, cos, sin);
    let kr = rope(b, k, batch, n, nh, hd, cos, sin);
    let attn = if rank4 {
        attention_rank4(b, qr, kr, v, batch, n, embed, nh, hd)
    } else {
        b.g.attention_(qr, kr, v, mask, nh, hd)
    };

    let gate = b.linear(
        &format!("{p}.attn.proj_attn_gate"),
        n1,
        embed,
        get(w, &format!("{p}.attn.proj_attn_gate.weight")),
        get(w, &format!("{p}.attn.proj_attn_gate.bias")),
    );
    let gate = b.sigmoid(gate);
    let gate4 =
        b.g.reshape_(gate, vec![batch as i64, n as i64, nh as i64, 1]);
    let attn4 =
        b.g.reshape_(attn, vec![batch as i64, n as i64, nh as i64, hd as i64]);
    let gated = b.g.mul(attn4, gate4);
    let gated =
        b.g.reshape_(gated, vec![batch as i64, n as i64, embed as i64]);

    let proj = b.linear(
        &format!("{p}.attn.proj"),
        gated,
        embed,
        get(w, &format!("{p}.attn.proj.weight")),
        get(w, &format!("{p}.attn.proj.bias")),
    );
    let x = b.g.add(x, proj);

    let n2g = b.vec1(
        &format!("{p}.norm2.weight"),
        get(w, &format!("{p}.norm2.weight")),
        true,
    );
    let n2b = b.vec1(
        &format!("{p}.norm2.bias"),
        get(w, &format!("{p}.norm2.bias")),
        true,
    );
    let n2 = b.g.ln(x, n2g, n2b, eps);
    let mlp_out = if w.contains_key(&format!("{p}.mlp.gate.gate.weight")) {
        moe_branch(b, n2, &format!("{p}.mlp"), w, moe, batch, n, embed)
    } else {
        let fc1_b = get(w, &format!("{p}.mlp.fc1.bias"));
        let up = b.linear(
            &format!("{p}.mlp.fc1"),
            n2,
            embed,
            get(w, &format!("{p}.mlp.fc1.weight")),
            fc1_b,
        );
        let up = b.g.gelu(up);
        b.linear(
            &format!("{p}.mlp.fc2"),
            up,
            fc1_b.len(),
            get(w, &format!("{p}.mlp.fc2.weight")),
            get(w, &format!("{p}.mlp.fc2.bias")),
        )
    };
    Ok(b.g.add(x, mlp_out))
}

/// Build the faithful encoder forward as MIR. Returns the graph, all bound
/// params (name → data), the trainable subset (name, node), and the output
/// node `[batch, n, embed]`.
pub fn build_faithful_encoder(
    cfg: &NeuroJepaConfig,
    w: &Weights,
    batch: usize,
    rank4: bool,
) -> Result<BuiltGraph> {
    let embed = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim();
    let n = cfg.num_patches();
    let eps = cfg.layer_norm_eps as f32;
    let mut b = FB::new("neurojepa_faithful_encoder");
    let moe = moe_params_of(cfg);

    let (cos_t, sin_t) = encoder_rope_tables(cfg, n);
    let cos = b.raw("rope.cos", cos_t, &[1, n, 1, hd], false);
    let sin = b.raw("rope.sin", sin_t, &[1, n, 1, hd], false);
    let mask = b.raw("attn.mask", vec![1.0; batch * n], &[batch, n], false);

    // Patch-embedded tokens are supplied as the graph input.
    let mut x = b.g.input("hidden", Shape::new(&[batch, n, embed], b.f));

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blocks.{l}");
        x = faithful_block(
            &mut b, x, &p, w, batch, n, embed, nh, hd, cos, sin, mask, eps, &moe, rank4,
        )?;
    }

    let ng = b.vec1("norm.weight", get(w, "norm.weight"), true);
    let nb = b.vec1("norm.bias", get(w, "norm.bias"), true);
    let out = b.g.ln(x, ng, nb, eps);
    b.g.set_outputs(vec![out]);

    let trainable: Vec<String> = b.trainable.iter().map(|(s, _)| s.clone()).collect();
    Ok((b.g, b.params, trainable, out))
}

/// Faithful JEPA training backward graph (L1 latent loss), for fixed masks.
pub struct FaithfulTrainGraph {
    /// Autodiff backward graph producing gradients for the trainable params.
    pub backward: Graph,
    /// Node id of the `d_output` (loss seed) input in `backward`.
    pub d_output: NodeId,
    /// Trainable parameter names, sorted, aligned with the gradient outputs.
    pub trainable: Vec<String>,
    /// Initial values for all bound params (name → data).
    pub init_params: HashMap<String, Vec<f32>>,
    /// Number of target (predicted) tokens.
    pub n_tgt: usize,
}

/// Build the combined encoder + predictor + L1 loss backward graph.
pub fn build_faithful_train(
    cfg: &NeuroJepaConfig,
    w: &Weights,
    masks_x: &[usize],
    masks_y: &[usize],
    mask_index: usize,
    batch: usize,
) -> Result<FaithfulTrainGraph> {
    use rlx_autodiff::grad_with_loss;
    let embed = cfg.hidden_size;
    let pred = cfg.pred_hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim();
    let pnh = cfg.pred_num_attention_heads;
    let phd = cfg.pred_head_dim();
    let nfull = cfg.num_patches();
    let eps = cfg.layer_norm_eps as f32;
    let n_ctxt = masks_x.len();
    let n_tgt = masks_y.len();
    let n = n_ctxt + n_tgt;
    let mut b = FB::new("neurojepa_faithful_train");
    let moe = moe_params_of(cfg);

    // ── Encoder over the full token set ──────────────────────
    let (cos_t, sin_t) = encoder_rope_tables(cfg, nfull);
    let ecos = b.raw("enc.rope.cos", cos_t, &[1, nfull, 1, hd], false);
    let esin = b.raw("enc.rope.sin", sin_t, &[1, nfull, 1, hd], false);
    let emask = b.raw(
        "enc.attn.mask",
        vec![1.0; batch * nfull],
        &[batch, nfull],
        false,
    );
    let mut x = b.g.input("hidden", Shape::new(&[batch, nfull, embed], b.f));
    for l in 0..cfg.num_hidden_layers {
        let p = format!("blocks.{l}");
        x = faithful_block(
            &mut b, x, &p, w, batch, nfull, embed, nh, hd, ecos, esin, emask, eps, &moe, false,
        )?;
    }
    let ng = b.vec1("norm.weight", get(w, "norm.weight"), true);
    let nb = b.vec1("norm.bias", get(w, "norm.bias"), true);
    let enc_tokens = b.g.ln(x, ng, nb, eps);

    // ── Gather context, run predictor ────────────────────────
    let ctxt_tile: Vec<f32> = (0..batch)
        .flat_map(|_| masks_x.iter().map(|&i| i as f32))
        .collect();
    let ctxt_idx = b.raw("pred.ctxt_idx", ctxt_tile, &[batch, n_ctxt], false);
    let ctxt = b.g.gather_(enc_tokens, ctxt_idx, 1);
    let xp = b.linear(
        "predictor_embed",
        ctxt,
        embed,
        get(w, "predictor_embed.weight"),
        get(w, "predictor_embed.bias"),
    );

    let mt = get(w, &format!("mask_tokens.{mask_index}"));
    let mut tiled = Vec::with_capacity(batch * n_tgt * pred);
    for _ in 0..batch * n_tgt {
        tiled.extend_from_slice(&mt[..pred]);
    }
    let pred_tokens = b.raw("pred.mask_tokens", tiled, &[batch, n_tgt, pred], false);
    let combined = b.g.concat_(vec![xp, pred_tokens], 1);

    let mut ids: Vec<usize> = Vec::with_capacity(n);
    ids.extend_from_slice(masks_x);
    ids.extend_from_slice(masks_y);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| ids[i]);
    let sorted_ids: Vec<usize> = order.iter().map(|&i| ids[i]).collect();
    let mut unsort = vec![0usize; n];
    for (newpos, &old) in order.iter().enumerate() {
        unsort[old] = newpos;
    }
    let tile = |v: &[usize]| -> Vec<f32> {
        (0..batch)
            .flat_map(|_| v.iter().map(|&x| x as f32))
            .collect()
    };
    let sort_node = b.raw("pred.sort_idx", tile(&order), &[batch, n], false);
    let unsort_node = b.raw("pred.unsort_idx", tile(&unsort), &[batch, n], false);
    let (pc, ps) = predictor_rope_tables(cfg, &sorted_ids);
    let pcos = b.raw("pred.rope.cos", pc, &[1, n, 1, phd], false);
    let psin = b.raw("pred.rope.sin", ps, &[1, n, 1, phd], false);
    let pmask = b.raw("pred.attn.mask", vec![1.0; batch * n], &[batch, n], false);

    let mut h = b.g.gather_(combined, sort_node, 1);
    for l in 0..cfg.pred_num_hidden_layers {
        let p = format!("predictor_blocks.{l}");
        h = faithful_block(
            &mut b, h, &p, w, batch, n, pred, pnh, phd, pcos, psin, pmask, eps, &moe, false,
        )?;
    }
    let png = b.vec1(
        "predictor_norm.weight",
        get(w, "predictor_norm.weight"),
        true,
    );
    let pnb = b.vec1("predictor_norm.bias", get(w, "predictor_norm.bias"), true);
    let normed = b.g.ln(h, png, pnb, eps);
    let unsorted = b.g.gather_(normed, unsort_node, 1);
    let target_slice = b.g.narrow_(unsorted, 1, n_ctxt, n_tgt);
    let preds = b.linear(
        "predictor_proj",
        target_slice,
        pred,
        get(w, "predictor_proj.weight"),
        get(w, "predictor_proj.bias"),
    );

    // ── L1 latent loss vs EMA-target tokens ──────────────────
    let target = b.g.input("target", Shape::new(&[batch, n_tgt, embed], b.f));
    let diff = b.g.sub(preds, target);
    let abs = {
        let s = b.g.shape(diff).clone();
        b.g.add_node(Op::Activation(Activation::Abs), vec![diff], s)
    };
    let loss = b.g.mean(abs, vec![0, 1, 2], false);
    b.g.set_outputs(vec![loss]);

    let trainable_pairs = b.trainable.clone();
    let init_params = b.params.clone();
    let (g, remap) = rlx_compile::legalize_broadcast::run_with_remap(b.g);
    let mut trainable: Vec<(String, NodeId)> = trainable_pairs
        .into_iter()
        .map(|(s, id)| (s, remap[&id]))
        .collect();
    trainable.sort_by(|a, c| a.0.cmp(&c.0));
    let wrt: Vec<NodeId> = trainable.iter().map(|(_, id)| *id).collect();
    let names: Vec<String> = trainable.into_iter().map(|(s, _)| s).collect();

    let bwd = grad_with_loss(&g, &wrt);
    let d_output = bwd
        .nodes()
        .iter()
        .find(|n| matches!(&n.op, Op::Input { name } if name == "d_output"))
        .map(|n| n.id)
        .ok_or_else(|| anyhow::anyhow!("backward missing d_output"))?;

    Ok(FaithfulTrainGraph {
        backward: bwd,
        d_output,
        trainable: names,
        init_params,
        n_tgt,
    })
}

/// Per-lane cos/sin tables `[n, pred_head_dim]` for predictor sorted positions.
fn predictor_rope_tables(cfg: &NeuroJepaConfig, sorted_ids: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let hd = cfg.pred_head_dim();
    let (d_dim, h_dim, w_dim) = cfg.pred_rope_segment_dims();
    let gs = cfg.grid_d();
    let n = sorted_ids.len();
    let mut cos = vec![1f32; n * hd];
    let mut sin = vec![0f32; n * hd];
    for (i, &id) in sorted_ids.iter().enumerate() {
        let tpf = gs * gs;
        let frame = id / tpf;
        let rem = id - tpf * frame;
        let height = rem / gs;
        let width = rem - gs * height;
        let segs = [
            (0usize, d_dim, frame as f32),
            (d_dim, h_dim, height as f32),
            (d_dim + h_dim, w_dim, width as f32),
        ];
        for (off, len, pos) in segs {
            if len == 0 {
                continue;
            }
            let m = len / 2;
            for l in 0..len {
                let ang = pos * 10_000f32.powf(-((l % m) as f32) / m as f32);
                cos[i * hd + off + l] = ang.cos();
                sin[i * hd + off + l] = ang.sin();
            }
        }
    }
    (cos, sin)
}

/// Build the faithful predictor forward as MIR for fixed masks. The input
/// `ctxt` is the encoder output at context positions `[batch, n_ctxt, embed]`.
pub fn build_faithful_predictor(
    cfg: &NeuroJepaConfig,
    w: &Weights,
    masks_x: &[usize],
    masks_y: &[usize],
    mask_index: usize,
    batch: usize,
) -> Result<BuiltGraph> {
    let embed = cfg.hidden_size;
    let pred = cfg.pred_hidden_size;
    let nh = cfg.pred_num_attention_heads;
    let hd = cfg.pred_head_dim();
    let eps = cfg.layer_norm_eps as f32;
    let n_ctxt = masks_x.len();
    let n_tgt = masks_y.len();
    let n = n_ctxt + n_tgt;
    let mut b = FB::new("neurojepa_faithful_predictor");
    let moe = moe_params_of(cfg);

    let mut ids: Vec<usize> = Vec::with_capacity(n);
    ids.extend_from_slice(masks_x);
    ids.extend_from_slice(masks_y);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| ids[i]);
    let sorted_ids: Vec<usize> = order.iter().map(|&i| ids[i]).collect();
    let mut unsort = vec![0usize; n];
    for (newpos, &old) in order.iter().enumerate() {
        unsort[old] = newpos;
    }
    let tile = |v: &[usize]| -> Vec<f32> {
        let mut out = Vec::with_capacity(batch * v.len());
        for _ in 0..batch {
            out.extend(v.iter().map(|&x| x as f32));
        }
        out
    };
    let sort_node = b.raw("pred.sort_idx", tile(&order), &[batch, n], false);
    let unsort_node = b.raw("pred.unsort_idx", tile(&unsort), &[batch, n], false);

    let (cos_t, sin_t) = predictor_rope_tables(cfg, &sorted_ids);
    let cos = b.raw("pred.rope.cos", cos_t, &[1, n, 1, hd], false);
    let sin = b.raw("pred.rope.sin", sin_t, &[1, n, 1, hd], false);
    let mask = b.raw("pred.attn.mask", vec![1.0; batch * n], &[batch, n], false);

    let ctxt = b.g.input("ctxt", Shape::new(&[batch, n_ctxt, embed], b.f));
    let x = b.linear(
        "predictor_embed",
        ctxt,
        embed,
        get(w, "predictor_embed.weight"),
        get(w, "predictor_embed.bias"),
    );

    // Mask tokens tiled to [batch, n_tgt, pred] (baked constant).
    let mt = get(w, &format!("mask_tokens.{mask_index}"));
    let mut tiled = Vec::with_capacity(batch * n_tgt * pred);
    for _ in 0..batch * n_tgt {
        tiled.extend_from_slice(&mt[..pred]);
    }
    let pred_tokens = b.raw("pred.mask_tokens", tiled, &[batch, n_tgt, pred], false);

    let combined = b.g.concat_(vec![x, pred_tokens], 1);
    let mut h = b.g.gather_(combined, sort_node, 1);

    for l in 0..cfg.pred_num_hidden_layers {
        let p = format!("predictor_blocks.{l}");
        h = faithful_block(
            &mut b, h, &p, w, batch, n, pred, nh, hd, cos, sin, mask, eps, &moe, false,
        )?;
    }
    let ng = b.vec1(
        "predictor_norm.weight",
        get(w, "predictor_norm.weight"),
        true,
    );
    let nb = b.vec1("predictor_norm.bias", get(w, "predictor_norm.bias"), true);
    let normed = b.g.ln(h, ng, nb, eps);

    let unsorted = b.g.gather_(normed, unsort_node, 1);
    let target = b.g.narrow_(unsorted, 1, n_ctxt, n_tgt);
    let out = b.linear(
        "predictor_proj",
        target,
        pred,
        get(w, "predictor_proj.weight"),
        get(w, "predictor_proj.bias"),
    );
    b.g.set_outputs(vec![out]);

    let trainable: Vec<String> = b.trainable.iter().map(|(s, _)| s.clone()).collect();
    Ok((b.g, b.params, trainable, out))
}

/// Compile the faithful predictor and run it on context tokens
/// `[n_ctxt, embed]` (batch 1). Returns `[n_tgt, embed]`.
pub fn compile_and_predict(
    cfg: &NeuroJepaConfig,
    w: &Weights,
    ctxt: &[f32],
    masks_x: &[usize],
    masks_y: &[usize],
    mask_index: usize,
    device: Device,
) -> Result<Vec<f32>> {
    use rlx_runtime::Session;
    let (g, params, _t, _o) = build_faithful_predictor(cfg, w, masks_x, masks_y, mask_index, 1)?;
    let (g, _remap) = rlx_compile::legalize_broadcast::run_with_remap(g);
    let opts = crate::compat::flow_bridge::compile_options_for_profile(
        &rlx_flow::CompileProfile::encoder(),
        device,
    );
    let mut compiled = Session::new(device).compile_with(g, &opts);
    for (name, data) in &params {
        compiled.set_param(name, data);
    }
    let mut out = compiled.run(&[("ctxt", ctxt)]);
    Ok(out.remove(0))
}

/// Compile the faithful encoder on `device` and encode a normalized volume
/// `[C, a0, a1, a2]`. Patch embedding is applied host-side. Returns
/// `[num_patches, embed]`.
pub fn compile_and_encode(
    cfg: &NeuroJepaConfig,
    w: &Weights,
    volume: &[f32],
    device: Device,
) -> Result<Vec<f32>> {
    use rlx_runtime::Session;

    // CoreML / ANE attention requires the rank-4 [B,H,S,D] layout.
    let rank4 = matches!(device, Device::Ane);
    let (g, params, _t, _out) = build_faithful_encoder(cfg, w, 1, rank4)?;
    let (g, _remap) = rlx_compile::legalize_broadcast::run_with_remap(g);
    let opts = crate::compat::flow_bridge::compile_options_for_profile(
        &rlx_flow::CompileProfile::encoder(),
        device,
    );
    let mut compiled = Session::new(device).compile_with(g, &opts);
    for (name, data) in &params {
        compiled.set_param(name, data);
    }

    let patch = PatchEmbedWeights {
        proj_w: get(w, "patch_embed.proj.weight").to_vec(),
        proj_b: get(w, "patch_embed.proj.bias").to_vec(),
        embed_dim: cfg.hidden_size,
        in_chans: cfg.in_chans,
        patch: cfg.patch_size,
    };
    let [a0, a1, a2] = cfg.img_size;
    let hidden = conv3d_patch_embed(&patch, volume, a0, a1, a2)?;
    let mut out = compiled.run(&[("hidden", hidden.as_slice())]);
    Ok(out.remove(0))
}
