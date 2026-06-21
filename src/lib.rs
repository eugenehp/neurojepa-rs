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

//! Neuro-JEPA — a bit-faithful Rust port of [NYUMedML/Neuro-JEPA], a V-JEPA-2
//! derived self-supervised model for volumetric 3-D brain MRI.
//!
//! The forward reproduces the reference PyTorch model lane-for-lane (validated
//! to f32 machine epsilon on identical weights): a per-axis 3-D conv patch
//! embed, gated 3-D-RoPE attention (fused `qkv` + per-head sigmoid gate +
//! the V-JEPA-2 dual-frequency rotation), exact (erf) GELU, a latent JEPA
//! predictor, DeepSeek-V3 bias-routing Mixture-of-Experts, and an attentive
//! pooler.
//!
//! Two equivalent execution paths share the same weights:
//! - [`faithful`] — the native CPU reference (straightforward loops; bit-exact).
//! - [`faithful_graph`] — an `rlx_ir` graph reused for the compiled
//!   multi-backend path (CPU / Metal / MLX / wgpu / CoreML) and for autodiff
//!   training.
//!
//! [`FaithfulModel`] and [`NeuroRunner`] are the public entry points; the
//! latter picks native (CPU) or compiled (other devices) automatically.
//!
//! [NYUMedML/Neuro-JEPA]: https://github.com/NYUMedML/Neuro-JEPA

#![warn(missing_docs)]

pub mod cli;
pub mod compat;
pub mod config;
pub mod faithful;
pub mod faithful_graph;
pub mod masks;
pub mod preprocess;
pub mod runner;

pub use config::{NeuroJepaConfig, rope_segment_dims};
pub use faithful::{
    FaithfulModel, MoeConfig, Weights, faithful_encode, faithful_jepa_loss, faithful_moe,
    faithful_pool, faithful_predict, load_faithful_weights, weights_from_map,
};
pub use faithful_graph::{
    FaithfulTrainGraph, MoeParams, build_faithful_encoder, build_faithful_predictor,
    build_faithful_train, compile_and_encode, compile_and_predict, compile_moe,
};
pub use masks::{MaskBlockConfig, MaskSampler, NeuroMasks};
pub use preprocess::{PatchEmbedWeights, conv3d_patch_embed, normalize_volume};
pub use runner::{
    NEUROJEPA_GGUF_ARCHES, NeuroOutput, NeuroPoolOutput, NeuroPredictOutput, NeuroRunner,
    NeuroRunnerBuilder,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic weights for shape/scale tests.
    fn fill(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let z = (i as u64).wrapping_mul(2_654_435_761).wrapping_add(seed);
                ((z % 13) as f32 - 6.0) * 0.02
            })
            .collect()
    }

    fn tiny_cfg() -> NeuroJepaConfig {
        NeuroJepaConfig {
            img_size: [4, 4, 4],
            patch_size: [2, 2, 2],
            in_chans: 1,
            hidden_size: 24,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            mlp_ratio: 4.0,
            layer_norm_eps: 1e-6,
            use_rope: true,
            pred_hidden_size: 24,
            pred_num_attention_heads: 4,
            pred_num_hidden_layers: 1,
            pred_mlp_ratio: 4.0,
            pred_num_mask_tokens: 1,
            pred_zero_init_mask_tokens: true,
            num_pooler_layers: 1,
            num_classes: 0,
            total_mask_ratio: 0.75,
            use_moe: false,
            moe_first_layer: 1,
            n_routed_experts: 4,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            moe_mlp_ratio: 2.0,
            norm_topk_prob: true,
            moe_aux_loss_weight: 0.01,
            moe_route_scale: 4.0,
            moe_softmax: true,
            moe_inter_dim: 0,
        }
    }

    /// Rectangular 2×3×2 grid (12 patches) — exercises non-cubic axis handling.
    fn noncubic_cfg() -> NeuroJepaConfig {
        NeuroJepaConfig {
            img_size: [4, 6, 4],
            patch_size: [2, 2, 2],
            ..tiny_cfg()
        }
    }

    fn sample_volume(cfg: &NeuroJepaConfig) -> Vec<f32> {
        let [d, h, w] = cfg.img_size;
        fill(cfg.in_chans * d * h * w, 999)
    }

    /// Encoder + predictor checkpoint in the reference (Meta) key layout.
    fn meta_weights(cfg: &NeuroJepaConfig) -> std::collections::HashMap<String, Vec<f32>> {
        let e = cfg.hidden_size;
        let h = cfg.intermediate_size();
        let nh = cfg.num_attention_heads;
        let pred = cfg.pred_hidden_size;
        let ph = cfg.pred_intermediate_size();
        let pnh = cfg.pred_num_attention_heads;
        let mut w = std::collections::HashMap::new();
        let mut put = |k: String, n: usize, s: u64| {
            w.insert(k, fill(n, s));
        };
        let block = |w: &mut dyn FnMut(String, usize, u64),
                     p: &str,
                     dim: usize,
                     hid: usize,
                     heads: usize| {
            w(format!("{p}.norm1.weight"), dim, 1);
            w(format!("{p}.norm1.bias"), dim, 2);
            w(format!("{p}.norm2.weight"), dim, 3);
            w(format!("{p}.norm2.bias"), dim, 4);
            w(format!("{p}.attn.qkv.weight"), 3 * dim * dim, 10);
            w(format!("{p}.attn.qkv.bias"), 3 * dim, 11);
            w(format!("{p}.attn.proj.weight"), dim * dim, 12);
            w(format!("{p}.attn.proj.bias"), dim, 13);
            w(format!("{p}.attn.proj_attn_gate.weight"), heads * dim, 14);
            w(format!("{p}.attn.proj_attn_gate.bias"), heads, 15);
            w(format!("{p}.mlp.fc1.weight"), hid * dim, 16);
            w(format!("{p}.mlp.fc1.bias"), hid, 17);
            w(format!("{p}.mlp.fc2.weight"), dim * hid, 18);
            w(format!("{p}.mlp.fc2.bias"), dim, 19);
        };
        for l in 0..cfg.num_hidden_layers {
            block(&mut put, &format!("blocks.{l}"), e, h, nh);
        }
        put("norm.weight".into(), e, 5);
        put("norm.bias".into(), e, 6);
        put("predictor_embed.weight".into(), pred * e, 20);
        put("predictor_embed.bias".into(), pred, 21);
        put("mask_tokens.0".into(), pred, 22);
        for l in 0..cfg.pred_num_hidden_layers {
            block(&mut put, &format!("predictor_blocks.{l}"), pred, ph, pnh);
        }
        put("predictor_norm.weight".into(), pred, 23);
        put("predictor_norm.bias".into(), pred, 24);
        put("predictor_proj.weight".into(), e * pred, 25);
        put("predictor_proj.bias".into(), e, 26);
        w
    }

    /// [`meta_weights`] plus patch embed and a depth-1 attentive pooler.
    fn meta_full_weights(cfg: &NeuroJepaConfig) -> std::collections::HashMap<String, Vec<f32>> {
        let e = cfg.hidden_size;
        let h = cfg.intermediate_size();
        let c = cfg.in_chans;
        let [p0, p1, p2] = cfg.patch_size;
        let mut w = meta_weights(cfg);
        w.insert(
            "patch_embed.proj.weight".into(),
            fill(e * c * p0 * p1 * p2, 30),
        );
        w.insert("patch_embed.proj.bias".into(), fill(e, 31));
        let cp = "pooler.cross_attention_block";
        w.insert("pooler.query_tokens".into(), fill(e, 40));
        w.insert(format!("{cp}.norm1.weight"), fill(e, 41));
        w.insert(format!("{cp}.norm1.bias"), fill(e, 42));
        w.insert(format!("{cp}.norm2.weight"), fill(e, 43));
        w.insert(format!("{cp}.norm2.bias"), fill(e, 44));
        w.insert(format!("{cp}.xattn.q.weight"), fill(e * e, 45));
        w.insert(format!("{cp}.xattn.q.bias"), fill(e, 46));
        w.insert(format!("{cp}.xattn.kv.weight"), fill(2 * e * e, 47));
        w.insert(format!("{cp}.xattn.kv.bias"), fill(2 * e, 48));
        w.insert(format!("{cp}.mlp.fc1.weight"), fill(h * e, 49));
        w.insert(format!("{cp}.mlp.fc1.bias"), fill(h, 50));
        w.insert(format!("{cp}.mlp.fc2.weight"), fill(e * h, 51));
        w.insert(format!("{cp}.mlp.fc2.bias"), fill(e, 52));
        w
    }

    #[test]
    fn base_config_dims() {
        let cfg = NeuroJepaConfig::vit_base();
        assert_eq!(cfg.hidden_size, 768);
        assert_eq!(cfg.grid_d(), 8);
        assert_eq!(cfg.grid_h(), 9);
        assert_eq!(cfg.grid_w(), 8);
        assert_eq!(cfg.num_patches(), 576);
    }

    #[test]
    fn mask_sampler_hits_ratio() {
        let cfg = NeuroJepaConfig::vit_base();
        let sampler = MaskSampler::from_config(&cfg);
        let masks = sampler.sample(3);
        assert!(!masks.context.is_empty());
        assert!(!masks.target.is_empty());
        let r = sampler.ratio(&masks);
        assert!(r > 0.55 && r < 0.95, "mask ratio {r} out of expected band");
        assert_eq!(masks.context.len() + masks.target.len(), cfg.num_patches());
    }

    /// Load a real `.safetensors` checkpoint through the public runner and run
    /// encode / predict / pool end to end.
    #[test]
    fn runner_loads_safetensors_checkpoint() {
        use rlx_runtime::Device;
        use safetensors::serialize_to_file;
        use safetensors::tensor::{Dtype, TensorView};

        let cfg = noncubic_cfg();
        let w = meta_full_weights(&cfg);

        // 1-D tensors: the faithful loader takes flat data, dims come from cfg.
        let dir = std::env::temp_dir().join(format!("neurojepa_runner_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let weights_path = dir.join("model.safetensors");
        let byte_bufs: Vec<(String, Vec<u8>)> = w
            .iter()
            .map(|(k, data)| {
                (
                    k.clone(),
                    data.iter().flat_map(|f| f.to_le_bytes()).collect(),
                )
            })
            .collect();
        let views: Vec<(String, TensorView)> = byte_bufs
            .iter()
            .map(|(k, bytes)| {
                (
                    k.clone(),
                    TensorView::new(Dtype::F32, vec![bytes.len() / 4], bytes).unwrap(),
                )
            })
            .collect();
        serialize_to_file(views, None, &weights_path).unwrap();

        let runner = NeuroRunner::builder()
            .weights(&weights_path)
            .config(cfg.clone())
            .batch(1)
            .build()
            .unwrap();
        assert!(runner.has_predictor());
        assert!(runner.has_pooler());
        assert_eq!(runner.config().num_patches(), 12);
        assert_eq!(runner.device(), Device::Cpu);

        let volume = sample_volume(&cfg);
        let enc = runner.encode_volume(&volume).unwrap();
        assert_eq!(enc.seq, 12);
        assert_eq!(enc.hidden, cfg.hidden_size);
        assert!(enc.per_batch[0].iter().all(|x| x.is_finite()));

        let masks = MaskSampler::from_config(runner.config()).sample(0);
        let pred = runner.predict(&enc, &masks).unwrap();
        assert_eq!(pred.num_target, masks.target.len());
        assert_eq!(
            pred.per_batch[0].len(),
            masks.target.len() * cfg.hidden_size
        );
        let pool = runner.pool(&enc).unwrap();
        assert_eq!(pool.embedding.len(), cfg.hidden_size);
        assert!(pool.embedding.iter().all(|x| x.is_finite()));

        std::fs::remove_dir_all(&dir).ok();
    }

    /// The faithful training graph compiles, gradients flow through the gated
    /// attention + dual-frequency RoPE, and the L1 loss decreases.
    #[test]
    fn faithful_training_reduces_loss() {
        use rlx_runtime::{Device, Session};
        let cfg = noncubic_cfg();
        let w = meta_weights(&cfg);
        let masks_x = [0usize, 2, 4, 6, 8];
        let masks_y = [1usize, 3, 5, 7, 9, 11];
        let tg = build_faithful_train(&cfg, &w, &masks_x, &masks_y, 0, 1).unwrap();

        let mut backward = Session::new(Device::Cpu).compile(tg.backward.clone());
        let mut weights = tg.init_params.clone();
        for (n, d) in &weights {
            backward.set_param(n, d);
        }
        let e = cfg.hidden_size;
        let hidden = fill(cfg.num_patches() * e, 777);
        let target = fill(masks_y.len() * e, 555);

        let mut losses = Vec::new();
        for _ in 0..25 {
            let outs = backward.run(&[
                ("hidden", hidden.as_slice()),
                ("target", target.as_slice()),
                ("d_output", &[1.0f32]),
            ]);
            losses.push(outs[0][0]);
            for (name, grad) in tg.trainable.iter().zip(outs.iter().skip(1)) {
                let wv = weights.get_mut(name).unwrap();
                for (p, g) in wv.iter_mut().zip(grad.iter()) {
                    *p -= 0.02 * g;
                }
                backward.set_param(name, wv);
            }
        }
        assert!(losses.iter().all(|l| l.is_finite()));
        assert!(
            losses.last().unwrap() < &losses[0],
            "faithful train loss did not decrease: {:?} -> {:?}",
            losses[0],
            losses.last().unwrap()
        );
    }

    #[cfg(any(feature = "metal", feature = "mlx", feature = "gpu"))]
    fn accel_device() -> rlx_runtime::Device {
        #[cfg(feature = "metal")]
        {
            rlx_runtime::Device::Metal
        }
        #[cfg(all(feature = "mlx", not(feature = "metal")))]
        {
            rlx_runtime::Device::Mlx
        }
        #[cfg(all(feature = "gpu", not(feature = "metal"), not(feature = "mlx")))]
        {
            rlx_runtime::Device::Gpu
        }
    }

    /// Real base-size memory / throughput check (12 layers, 768-dim, 576
    /// patches). `#[ignore]`d — run explicitly:
    /// `cargo test -p neurojepa faithful_base_scale -- --ignored --nocapture`
    /// (add `--features metal` for the device path).
    #[test]
    #[ignore]
    fn faithful_base_scale_runs() {
        use rlx_runtime::Device;
        let mut cfg = NeuroJepaConfig::vit_base();
        cfg.use_moe = false;
        let w = meta_full_weights(&cfg);
        let [a0, a1, a2] = cfg.img_size;
        let volume = fill(cfg.in_chans * a0 * a1 * a2, 1);

        let t0 = std::time::Instant::now();
        let cpu = compile_and_encode(&cfg, &w, &volume, Device::Cpu).unwrap();
        eprintln!(
            "[scale] CPU base encode: {} tokens × {} in {:?}",
            cfg.num_patches(),
            cfg.hidden_size,
            t0.elapsed()
        );
        assert_eq!(cpu.len(), cfg.num_patches() * cfg.hidden_size);
        assert!(cpu.iter().all(|x| x.is_finite()));

        #[cfg(any(feature = "metal", feature = "mlx", feature = "gpu"))]
        {
            let dev = accel_device();
            let t1 = std::time::Instant::now();
            let g = compile_and_encode(&cfg, &w, &volume, dev).unwrap();
            eprintln!("[scale] {dev:?} base encode in {:?}", t1.elapsed());
            assert_eq!(g.len(), cpu.len());
            assert!(g.iter().all(|x| x.is_finite()));
            let dot: f32 = cpu.iter().zip(&g).map(|(a, b)| a * b).sum();
            let na: f32 = cpu.iter().map(|a| a * a).sum::<f32>().sqrt();
            let nb: f32 = g.iter().map(|a| a * a).sum::<f32>().sqrt();
            eprintln!(
                "[scale] {dev:?} vs CPU cosine = {:.6}",
                dot / (na * nb).max(1e-12)
            );
        }
    }
}
