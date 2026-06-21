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

//! Bit-faithful native forward matching the reference Neuro-JEPA PyTorch model
//! (`models/utils/modules.py`, `vision_transformer.py`, `predictor.py`).
//!
//! Differences from a stock ViT that this module reproduces exactly:
//! - fused `qkv` projection with bias;
//! - per-head **sigmoid attention gate** (`proj_attn_gate`) applied to the
//!   attention output before the output projection;
//! - the V-JEPA-2 `rotate_queries_or_keys` RoPE with its duplicated-frequency
//!   broadcast (cos/sin indexed by absolute lane `j mod (seg/2)`);
//! - per-axis position decomposition `(frame, height, width)` from the flat
//!   token id, with the encoder using `(grid0*grid1, grid1)` strides and the
//!   predictor using `(grid_size^2, grid_size)` (square-grid assumption);
//! - exact (erf) GELU.
//!
//! Matmuls use straightforward loops (correct for any row count and free of the
//! BLAS fast-path row cap), so this path is the reference; the compiled graph is
//! the performance path.

use super::config::NeuroJepaConfig;
use super::preprocess::{PatchEmbedWeights, conv3d_patch_embed};
use crate::compat::weight_map::WeightMap;
use anyhow::Result;
use std::collections::HashMap;
use std::path::Path;

/// Flat parameter tensors keyed by the reference PyTorch state-dict names.
pub type Weights = HashMap<String, Vec<f32>>;

/// Collect every tensor of a [`WeightMap`] as flat f32 (state-dict names kept).
pub fn weights_from_map(mut wm: WeightMap) -> Weights {
    let keys: Vec<String> = wm.keys().map(|s| s.to_string()).collect();
    let mut w = HashMap::new();
    for k in keys {
        if let Ok((data, _shape)) = wm.take(&k) {
            w.insert(k, data);
        }
    }
    w
}

/// Load a Neuro-JEPA checkpoint (safetensors / GGUF) into a [`Weights`] map for
/// the bit-faithful native forward.
pub fn load_faithful_weights(path: impl AsRef<Path>) -> Result<Weights> {
    let wm = crate::compat::load_weight_map(path, super::runner::NEUROJEPA_GGUF_ARCHES)?;
    Ok(weights_from_map(wm))
}

fn g<'a>(w: &'a Weights, k: &str) -> &'a [f32] {
    w.get(k).unwrap_or_else(|| panic!("missing weight `{k}`"))
}

/// Abramowitz-Stegun 7.1.26 erf approximation (max abs error ~1.5e-7).
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_7) * t
            + 0.254_829_6)
            * t
            * (-x * x).exp();
    if x < 0.0 { -y } else { y }
}

/// Exact GELU (`nn.GELU` default), in place.
fn gelu_exact(x: &mut [f32]) {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        *v = 0.5 * *v * (1.0 + erf(*v * inv_sqrt2));
    }
}

/// `y = x @ w^T + b` with PyTorch weight layout `w[out, in]`. x is `[rows, in]`.
fn linearf(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    b: &[f32],
    out_dim: usize,
) -> Vec<f32> {
    let mut y = vec![0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = b[o];
            for i in 0..in_dim {
                acc += xr[i] * wr[i];
            }
            y[r * out_dim + o] = acc;
        }
    }
    y
}

fn layernorm(x: &[f32], rows: usize, dim: usize, w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut y = vec![0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean = xr.iter().sum::<f32>() / dim as f32;
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..dim {
            y[r * dim + i] = (xr[i] - mean) * inv * w[i] + b[i];
        }
    }
    y
}

/// In-place RoPE on `row[off..off+seg]` matching `rotate_queries_or_keys`.
fn rotate_seg(row: &mut [f32], off: usize, seg: usize, pos: f32) {
    if seg == 0 {
        return;
    }
    let m = seg / 2;
    let xs: Vec<f32> = row[off..off + seg].to_vec();
    for i in 0..m {
        // cos/sin indexed by absolute lane (duplicated-frequency broadcast).
        let f0 = pos * 10_000f32.powf(-(((2 * i) % m) as f32) / m as f32);
        let f1 = pos * 10_000f32.powf(-(((2 * i + 1) % m) as f32) / m as f32);
        let (x0, x1) = (xs[2 * i], xs[2 * i + 1]);
        row[off + 2 * i] = x0 * f0.cos() - x1 * f0.sin();
        row[off + 2 * i + 1] = x1 * f1.cos() + x0 * f1.sin();
    }
}

/// Per-axis positions for token `id`, encoder strides `(g0*g1, g1)`.
fn pos_encoder(id: usize, g0: usize, g1: usize) -> (f32, f32, f32) {
    let tpf = g0 * g1;
    let frame = id / tpf;
    let rem = id - tpf * frame;
    let height = rem / g1;
    let width = rem - g1 * height;
    (frame as f32, height as f32, width as f32)
}

/// Per-axis positions for patch `id`, predictor strides `(gs^2, gs)`.
fn pos_predictor(id: usize, gs: usize) -> (f32, f32, f32) {
    let tpf = gs * gs;
    let frame = id / tpf;
    let rem = id - tpf * frame;
    let height = rem / gs;
    let width = rem - gs * height;
    (frame as f32, height as f32, width as f32)
}

#[allow(clippy::too_many_arguments)]
fn gated_rope_attention(
    n1: &[f32],
    n: usize,
    embed: usize,
    nh: usize,
    hd: usize,
    seg: (usize, usize, usize),
    positions: &[(f32, f32, f32)],
    qkv_w: &[f32],
    qkv_b: &[f32],
    proj_w: &[f32],
    proj_b: &[f32],
    gate_w: &[f32],
    gate_b: &[f32],
) -> Vec<f32> {
    let (d_dim, h_dim, w_dim) = seg;
    let qkv = linearf(n1, n, embed, qkv_w, qkv_b, 3 * embed);
    // Split heads: q/k/v[head][token][hd].
    let mut q = vec![0f32; nh * n * hd];
    let mut k = vec![0f32; nh * n * hd];
    let mut v = vec![0f32; nh * n * hd];
    for t in 0..n {
        for h in 0..nh {
            for d in 0..hd {
                let base = t * 3 * embed + h * hd + d;
                q[(h * n + t) * hd + d] = qkv[base];
                k[(h * n + t) * hd + d] = qkv[base + embed];
                v[(h * n + t) * hd + d] = qkv[base + 2 * embed];
            }
        }
    }
    // RoPE per head/token across the three axis segments.
    for h in 0..nh {
        for t in 0..n {
            let (pd, ph, pw) = positions[t];
            let qrow = &mut q[(h * n + t) * hd..(h * n + t + 1) * hd];
            rotate_seg(qrow, 0, d_dim, pd);
            rotate_seg(qrow, d_dim, h_dim, ph);
            rotate_seg(qrow, d_dim + h_dim, w_dim, pw);
            let krow = &mut k[(h * n + t) * hd..(h * n + t + 1) * hd];
            rotate_seg(krow, 0, d_dim, pd);
            rotate_seg(krow, d_dim, h_dim, ph);
            rotate_seg(krow, d_dim + h_dim, w_dim, pw);
        }
    }
    // Scaled dot-product attention per head.
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn = vec![0f32; nh * n * hd];
    let mut scores = vec![0f32; n];
    for h in 0..nh {
        for i in 0..n {
            let qi = &q[(h * n + i) * hd..(h * n + i + 1) * hd];
            let mut maxs = f32::NEG_INFINITY;
            for j in 0..n {
                let kj = &k[(h * n + j) * hd..(h * n + j + 1) * hd];
                let mut s = 0.0;
                for d in 0..hd {
                    s += qi[d] * kj[d];
                }
                scores[j] = s * scale;
                maxs = maxs.max(scores[j]);
            }
            let mut sum = 0.0;
            for s in scores.iter_mut() {
                *s = (*s - maxs).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let out = &mut attn[(h * n + i) * hd..(h * n + i + 1) * hd];
            for j in 0..n {
                let p = scores[j] * inv;
                let vj = &v[(h * n + j) * hd..(h * n + j + 1) * hd];
                for d in 0..hd {
                    out[d] += p * vj[d];
                }
            }
        }
    }
    // Per-head sigmoid gate, then merge heads.
    let gate = linearf(n1, n, embed, gate_w, gate_b, nh);
    let mut merged = vec![0f32; n * embed];
    for t in 0..n {
        for h in 0..nh {
            let s = 1.0 / (1.0 + (-gate[t * nh + h]).exp());
            for d in 0..hd {
                merged[t * embed + h * hd + d] = attn[(h * n + t) * hd + d] * s;
            }
        }
    }
    linearf(&merged, n, embed, proj_w, proj_b, embed)
}

fn add_into(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y.iter()) {
        *a += b;
    }
}

/// Faithful encoder forward. `volume` is `[C, a0, a1, a2]` matching the
/// reference input `[B,C,H,W,D]` (B=1). Returns `[N, embed]` post final norm.
pub fn faithful_encode(cfg: &NeuroJepaConfig, w: &Weights, volume: &[f32]) -> Vec<f32> {
    let embed = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim();
    let seg = cfg.rope_segment_dims();
    let (g0, g1) = (cfg.grid_d(), cfg.grid_h());
    let n = cfg.num_patches();
    let eps = cfg.layer_norm_eps as f32;
    let [a0, a1, a2] = cfg.img_size;

    let patch = PatchEmbedWeights {
        proj_w: g(w, "patch_embed.proj.weight").to_vec(),
        proj_b: g(w, "patch_embed.proj.bias").to_vec(),
        embed_dim: embed,
        in_chans: cfg.in_chans,
        patch: cfg.patch_size,
    };
    let mut x = conv3d_patch_embed(&patch, volume, a0, a1, a2).expect("patch embed");

    let positions: Vec<(f32, f32, f32)> = (0..n).map(|id| pos_encoder(id, g0, g1)).collect();

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blocks.{l}");
        let n1 = layernorm(
            &x,
            n,
            embed,
            g(w, &format!("{p}.norm1.weight")),
            g(w, &format!("{p}.norm1.bias")),
            eps,
        );
        let attn = gated_rope_attention(
            &n1,
            n,
            embed,
            nh,
            hd,
            seg,
            &positions,
            g(w, &format!("{p}.attn.qkv.weight")),
            g(w, &format!("{p}.attn.qkv.bias")),
            g(w, &format!("{p}.attn.proj.weight")),
            g(w, &format!("{p}.attn.proj.bias")),
            g(w, &format!("{p}.attn.proj_attn_gate.weight")),
            g(w, &format!("{p}.attn.proj_attn_gate.bias")),
        );
        add_into(&mut x, &attn);

        let n2 = layernorm(
            &x,
            n,
            embed,
            g(w, &format!("{p}.norm2.weight")),
            g(w, &format!("{p}.norm2.bias")),
            eps,
        );
        let ffn = if w.contains_key(&format!("{p}.mlp.gate.gate.weight")) {
            let mc = MoeConfig {
                n_routed: cfg.n_routed_experts,
                n_shared: cfg.n_shared_experts,
                n_activated: cfg.num_experts_per_tok,
                inter: cfg.moe_intermediate_size(),
                route_scale: cfg.moe_route_scale,
                softmax: cfg.moe_softmax,
            };
            faithful_moe(&n2, n, embed, w, &format!("{p}.mlp"), &mc)
        } else {
            let fc1_b = g(w, &format!("{p}.mlp.fc1.bias"));
            let hidden = fc1_b.len();
            let mut h = linearf(
                &n2,
                n,
                embed,
                g(w, &format!("{p}.mlp.fc1.weight")),
                fc1_b,
                hidden,
            );
            gelu_exact(&mut h);
            linearf(
                &h,
                n,
                hidden,
                g(w, &format!("{p}.mlp.fc2.weight")),
                g(w, &format!("{p}.mlp.fc2.bias")),
                embed,
            )
        };
        add_into(&mut x, &ffn);
    }

    layernorm(&x, n, embed, g(w, "norm.weight"), g(w, "norm.bias"), eps)
}

/// DeepSeek-V3 "bias" MoE hyperparameters consumed by [`faithful_moe`].
pub struct MoeConfig {
    /// Number of routed experts.
    pub n_routed: usize,
    /// Number of shared experts (always-on, merged into one MLP).
    pub n_shared: usize,
    /// Experts activated per token (top-k).
    pub n_activated: usize,
    /// Per-expert MLP intermediate (hidden) size.
    pub inter: usize,
    /// Scale applied to the routed expert weights.
    pub route_scale: f32,
    /// `true` = softmax scoring (no top-k renorm), `false` = sigmoid (renorm).
    pub softmax: bool,
}

fn expert_mlp(x: &[f32], rows: usize, dim: usize, w: &Weights, p: &str, hidden: usize) -> Vec<f32> {
    let mut h = linearf(
        x,
        rows,
        dim,
        g(w, &format!("{p}.fc1.weight")),
        g(w, &format!("{p}.fc1.bias")),
        hidden,
    );
    gelu_exact(&mut h);
    linearf(
        &h,
        rows,
        hidden,
        g(w, &format!("{p}.fc2.weight")),
        g(w, &format!("{p}.fc2.bias")),
        dim,
    )
}

/// Bit-faithful DeepSeek-V3 "bias" MoE matching `moe.py` `MoE.forward`.
pub fn faithful_moe(
    x: &[f32],
    rows: usize,
    dim: usize,
    w: &Weights,
    prefix: &str,
    mc: &MoeConfig,
) -> Vec<f32> {
    let pfx = if prefix.is_empty() {
        String::new()
    } else {
        format!("{prefix}.")
    };
    let gate_w = g(w, &format!("{pfx}gate.gate.weight")); // [n_routed, dim], no bias
    let gate_bias = g(w, &format!("{pfx}gate.bias")); // selection bias buffer
    let nr = mc.n_routed;

    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        // gate logits → scores
        let mut scores = vec![0f32; nr];
        for e in 0..nr {
            let we = &gate_w[e * dim..(e + 1) * dim];
            let mut s = 0.0;
            for i in 0..dim {
                s += xr[i] * we[i];
            }
            scores[e] = s;
        }
        if mc.softmax {
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in scores.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for s in scores.iter_mut() {
                *s /= sum;
            }
        } else {
            for s in scores.iter_mut() {
                *s = 1.0 / (1.0 + (-*s).exp());
            }
        }
        let original = scores.clone();
        // top-k by (score + bias)
        let mut order: Vec<usize> = (0..nr).collect();
        order.sort_by(|&a, &b| {
            (original[b] + gate_bias[b])
                .partial_cmp(&(original[a] + gate_bias[a]))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let sel = &order[..mc.n_activated];
        let mut weights: Vec<f32> = sel.iter().map(|&e| original[e]).collect();
        if !mc.softmax {
            let denom = weights.iter().sum::<f32>().max(1e-9);
            for wv in weights.iter_mut() {
                *wv /= denom;
            }
        }
        for wv in weights.iter_mut() {
            *wv *= mc.route_scale;
        }
        // routed experts
        let dst = &mut out[r * dim..(r + 1) * dim];
        for (si, &e) in sel.iter().enumerate() {
            let y = expert_mlp(xr, 1, dim, w, &format!("{pfx}experts.{e}"), mc.inter);
            for i in 0..dim {
                dst[i] += weights[si] * y[i];
            }
        }
    }
    // shared experts: single MLP, hidden = n_shared * inter
    let z = expert_mlp(
        x,
        rows,
        dim,
        w,
        &format!("{pfx}shared_experts"),
        mc.n_shared * mc.inter,
    );
    for i in 0..out.len() {
        out[i] += z[i];
    }
    out
}

/// Positions used by the predictor (square-grid assumption); exposed for tests.
pub fn predictor_positions(patch_ids: &[usize], grid_size: usize) -> Vec<(f32, f32, f32)> {
    patch_ids
        .iter()
        .map(|&id| pos_predictor(id, grid_size))
        .collect()
}

/// Bit-faithful predictor matching `predictor.py` `VisionTransformerPredictor.forward`.
///
/// `enc_ctxt` is the encoder output at the context positions `[n_ctxt, embed]`;
/// `masks_x` / `masks_y` are the context / target patch indices. Returns the
/// projected target-token predictions `[n_tgt, embed]`.
pub fn faithful_predict(
    cfg: &NeuroJepaConfig,
    w: &Weights,
    enc_ctxt: &[f32],
    masks_x: &[usize],
    masks_y: &[usize],
    mask_index: usize,
) -> Vec<f32> {
    let embed = cfg.hidden_size;
    let pred = cfg.pred_hidden_size;
    let nh = cfg.pred_num_attention_heads;
    let hd = cfg.pred_head_dim();
    let seg = cfg.pred_rope_segment_dims();
    let gs = cfg.grid_d();
    let eps = cfg.layer_norm_eps as f32;
    let n_ctxt = masks_x.len();
    let n_tgt = masks_y.len();
    let n = n_ctxt + n_tgt;

    // Map context tokens to predictor dim.
    let mut x = linearf(
        enc_ctxt,
        n_ctxt,
        embed,
        g(w, "predictor_embed.weight"),
        g(w, "predictor_embed.bias"),
        pred,
    );
    // Append mask tokens (use_rope → no positional embedding added).
    let mt = g(w, &format!("mask_tokens.{mask_index}"));
    for _ in 0..n_tgt {
        x.extend_from_slice(&mt[..pred]);
    }
    let mut ids: Vec<usize> = Vec::with_capacity(n);
    ids.extend_from_slice(masks_x);
    ids.extend_from_slice(masks_y);

    // Sort by patch index.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| ids[i]);
    let mut sx = vec![0f32; n * pred];
    let mut sid = vec![0usize; n];
    for (ni, &oi) in order.iter().enumerate() {
        sid[ni] = ids[oi];
        sx[ni * pred..(ni + 1) * pred].copy_from_slice(&x[oi * pred..(oi + 1) * pred]);
    }
    let positions = predictor_positions(&sid, gs);

    let mut h = sx;
    for l in 0..cfg.pred_num_hidden_layers {
        let p = format!("predictor_blocks.{l}");
        let n1 = layernorm(
            &h,
            n,
            pred,
            g(w, &format!("{p}.norm1.weight")),
            g(w, &format!("{p}.norm1.bias")),
            eps,
        );
        let attn = gated_rope_attention(
            &n1,
            n,
            pred,
            nh,
            hd,
            seg,
            &positions,
            g(w, &format!("{p}.attn.qkv.weight")),
            g(w, &format!("{p}.attn.qkv.bias")),
            g(w, &format!("{p}.attn.proj.weight")),
            g(w, &format!("{p}.attn.proj.bias")),
            g(w, &format!("{p}.attn.proj_attn_gate.weight")),
            g(w, &format!("{p}.attn.proj_attn_gate.bias")),
        );
        add_into(&mut h, &attn);
        let n2 = layernorm(
            &h,
            n,
            pred,
            g(w, &format!("{p}.norm2.weight")),
            g(w, &format!("{p}.norm2.bias")),
            eps,
        );
        let fc1_b = g(w, &format!("{p}.mlp.fc1.bias"));
        let hidden = fc1_b.len();
        let mut up = linearf(
            &n2,
            n,
            pred,
            g(w, &format!("{p}.mlp.fc1.weight")),
            fc1_b,
            hidden,
        );
        gelu_exact(&mut up);
        let ffn = linearf(
            &up,
            n,
            hidden,
            g(w, &format!("{p}.mlp.fc2.weight")),
            g(w, &format!("{p}.mlp.fc2.bias")),
            pred,
        );
        add_into(&mut h, &ffn);
    }
    let h = layernorm(
        &h,
        n,
        pred,
        g(w, "predictor_norm.weight"),
        g(w, "predictor_norm.bias"),
        eps,
    );

    // Unsort and take target slice.
    let mut un = vec![0f32; n * pred];
    for (ni, &oi) in order.iter().enumerate() {
        un[oi * pred..(oi + 1) * pred].copy_from_slice(&h[ni * pred..(ni + 1) * pred]);
    }
    let target = &un[n_ctxt * pred..];
    linearf(
        target,
        n_tgt,
        pred,
        g(w, "predictor_proj.weight"),
        g(w, "predictor_proj.bias"),
        embed,
    )
}

/// Cross-attention pooler block (`CrossAttentionBlock`, depth-1 default).
///
/// `q` is `[n_q, embed]`, `ctx` is `[n, embed]`. Matches `attentive_pooler.py`
/// for `complete_block=True, depth=1`: `q + xattn(q, norm1(ctx))`, then
/// `q + mlp(norm2(q))`. Cross-attention has fused `kv` and no output projection.
pub fn faithful_pool(
    cfg: &NeuroJepaConfig,
    w: &Weights,
    ctx: &[f32],
    n: usize,
    num_queries: usize,
) -> Vec<f32> {
    let embed = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = embed / nh;
    let eps = cfg.layer_norm_eps as f32;
    let scale = 1.0 / (hd as f32).sqrt();

    let mut q = g(w, "pooler.query_tokens")[..num_queries * embed].to_vec();
    let cn = layernorm(
        ctx,
        n,
        embed,
        g(w, "pooler.cross_attention_block.norm1.weight"),
        g(w, "pooler.cross_attention_block.norm1.bias"),
        eps,
    );
    // q projection; kv fused projection on the normalized context.
    let qp = linearf(
        &q,
        num_queries,
        embed,
        g(w, "pooler.cross_attention_block.xattn.q.weight"),
        g(w, "pooler.cross_attention_block.xattn.q.bias"),
        embed,
    );
    let kv = linearf(
        &cn,
        n,
        embed,
        g(w, "pooler.cross_attention_block.xattn.kv.weight"),
        g(w, "pooler.cross_attention_block.xattn.kv.bias"),
        2 * embed,
    );
    // attention: queries attend to context.
    let mut attn = vec![0f32; num_queries * embed];
    let mut scores = vec![0f32; n];
    for h in 0..nh {
        for i in 0..num_queries {
            let mut maxs = f32::NEG_INFINITY;
            for j in 0..n {
                let mut s = 0.0;
                for d in 0..hd {
                    s += qp[i * embed + h * hd + d] * kv[j * 2 * embed + h * hd + d];
                }
                scores[j] = s * scale;
                maxs = maxs.max(scores[j]);
            }
            let mut sum = 0.0;
            for s in scores.iter_mut() {
                *s = (*s - maxs).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for d in 0..hd {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += scores[j] * inv * kv[j * 2 * embed + embed + h * hd + d];
                }
                attn[i * embed + h * hd + d] = acc;
            }
        }
    }
    for i in 0..q.len() {
        q[i] += attn[i];
    }
    let n2 = layernorm(
        &q,
        num_queries,
        embed,
        g(w, "pooler.cross_attention_block.norm2.weight"),
        g(w, "pooler.cross_attention_block.norm2.bias"),
        eps,
    );
    let fc1_b = g(w, "pooler.cross_attention_block.mlp.fc1.bias");
    let hidden = fc1_b.len();
    let mut up = linearf(
        &n2,
        num_queries,
        embed,
        g(w, "pooler.cross_attention_block.mlp.fc1.weight"),
        fc1_b,
        hidden,
    );
    gelu_exact(&mut up);
    let ffn = linearf(
        &up,
        num_queries,
        hidden,
        g(w, "pooler.cross_attention_block.mlp.fc2.weight"),
        g(w, "pooler.cross_attention_block.mlp.fc2.bias"),
        embed,
    );
    for i in 0..q.len() {
        q[i] += ffn[i];
    }
    q
}

/// Loadable bit-faithful Neuro-JEPA model for native inference.
pub struct FaithfulModel {
    /// Architecture / hyperparameter configuration.
    pub cfg: NeuroJepaConfig,
    /// Flat parameter tensors keyed by reference state-dict names.
    pub weights: Weights,
}

impl FaithfulModel {
    /// Build a model from an already-loaded config and [`Weights`] map.
    pub fn from_weights(cfg: NeuroJepaConfig, weights: Weights) -> Self {
        Self { cfg, weights }
    }

    /// Load a checkpoint (safetensors / GGUF) for the faithful forward.
    pub fn load(cfg: NeuroJepaConfig, path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            cfg,
            weights: load_faithful_weights(path)?,
        })
    }

    /// Whether a parameter tensor with the given state-dict `key` is present.
    pub fn has(&self, key: &str) -> bool {
        self.weights.contains_key(key)
    }

    /// Encode a normalized volume `[C, a0, a1, a2]` → `[num_patches, embed]`.
    pub fn encode(&self, volume: &[f32]) -> Vec<f32> {
        faithful_encode(&self.cfg, &self.weights, volume)
    }

    /// Predict target latents from context encoder tokens.
    pub fn predict(
        &self,
        enc_ctxt: &[f32],
        masks_x: &[usize],
        masks_y: &[usize],
        mask_index: usize,
    ) -> Vec<f32> {
        faithful_predict(
            &self.cfg,
            &self.weights,
            enc_ctxt,
            masks_x,
            masks_y,
            mask_index,
        )
    }

    /// Attentive-pool encoder tokens `[n, embed]` → `[num_queries, embed]`.
    pub fn pool(&self, ctx: &[f32], n: usize, num_queries: usize) -> Vec<f32> {
        faithful_pool(&self.cfg, &self.weights, ctx, n, num_queries)
    }

    /// Encode via the compiled multi-backend graph on `device` (Metal / MLX /
    /// CUDA / …). Numerically matches [`Self::encode`].
    pub fn encode_compiled(&self, volume: &[f32], device: rlx_runtime::Device) -> Result<Vec<f32>> {
        super::faithful_graph::compile_and_encode(&self.cfg, &self.weights, volume, device)
    }

    /// Predict via the compiled multi-backend graph on `device`.
    pub fn predict_compiled(
        &self,
        enc_ctxt: &[f32],
        masks_x: &[usize],
        masks_y: &[usize],
        mask_index: usize,
        device: rlx_runtime::Device,
    ) -> Result<Vec<f32>> {
        super::faithful_graph::compile_and_predict(
            &self.cfg,
            &self.weights,
            enc_ctxt,
            masks_x,
            masks_y,
            mask_index,
            device,
        )
    }
}

/// JEPA latent loss matching `jepa_loss.py` (`|z - h|^loss_exp / loss_exp`,
/// mean over feature dim then over tokens). `loss_exp = 1.0` is L1.
pub fn faithful_jepa_loss(z: &[f32], h: &[f32], n_tgt: usize, dim: usize, loss_exp: f32) -> f32 {
    let mut acc = 0.0f32;
    for t in 0..n_tgt {
        let mut per = 0.0f32;
        for d in 0..dim {
            let diff = (z[t * dim + d] - h[t * dim + d]).abs();
            per += diff.powf(loss_exp) / loss_exp;
        }
        acc += per / dim as f32;
    }
    acc / n_tgt as f32
}
