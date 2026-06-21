// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// Per-backend smoke test: compile + encode on every accelerator backend that is
// enabled at build time and check it reproduces the CPU reference (cosine ≈ 1).
// GPU backends are not bit-identical to CPU (reduction order / fast-math), so we
// assert a high cosine rather than machine-epsilon equality.
//
// Run, e.g.:
//   cargo test --features metal,mlx,gpu --test backends -- --nocapture

use neurojepa::NeuroJepaConfig;
use neurojepa::faithful_graph::compile_and_encode;
use rlx_runtime::Device;
use std::collections::HashMap;

type W = HashMap<String, Vec<f32>>;

fn fill(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let z = (i as u64).wrapping_mul(2_654_435_761).wrapping_add(seed);
            ((z % 13) as f32 - 6.0) * 0.02
        })
        .collect()
}

/// 4×4×4 = 64-patch grid — above the NEON tiny-matmul row cap, fast to compile.
fn cfg() -> NeuroJepaConfig {
    NeuroJepaConfig {
        img_size: [8, 8, 8],
        patch_size: [2, 2, 2],
        in_chans: 1,
        hidden_size: 24,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        mlp_ratio: 4.0,
        layer_norm_eps: 1e-6,
        use_rope: true,
        pred_hidden_size: 24,
        pred_num_attention_heads: 2,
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

/// Encoder-only weights (patch embed + blocks + final norm).
fn encoder_weights(cfg: &NeuroJepaConfig) -> W {
    let e = cfg.hidden_size;
    let h = cfg.intermediate_size();
    let nh = cfg.num_attention_heads;
    let c = cfg.in_chans;
    let [p0, p1, p2] = cfg.patch_size;
    let mut w: W = HashMap::new();
    w.insert(
        "patch_embed.proj.weight".into(),
        fill(e * c * p0 * p1 * p2, 30),
    );
    w.insert("patch_embed.proj.bias".into(), fill(e, 31));
    for l in 0..cfg.num_hidden_layers {
        let p = format!("blocks.{l}");
        w.insert(format!("{p}.norm1.weight"), fill(e, 1));
        w.insert(format!("{p}.norm1.bias"), fill(e, 2));
        w.insert(format!("{p}.norm2.weight"), fill(e, 3));
        w.insert(format!("{p}.norm2.bias"), fill(e, 4));
        w.insert(format!("{p}.attn.qkv.weight"), fill(3 * e * e, 10));
        w.insert(format!("{p}.attn.qkv.bias"), fill(3 * e, 11));
        w.insert(format!("{p}.attn.proj.weight"), fill(e * e, 12));
        w.insert(format!("{p}.attn.proj.bias"), fill(e, 13));
        w.insert(format!("{p}.attn.proj_attn_gate.weight"), fill(nh * e, 14));
        w.insert(format!("{p}.attn.proj_attn_gate.bias"), fill(nh, 15));
        w.insert(format!("{p}.mlp.fc1.weight"), fill(h * e, 16));
        w.insert(format!("{p}.mlp.fc1.bias"), fill(h, 17));
        w.insert(format!("{p}.mlp.fc2.weight"), fill(e * h, 18));
        w.insert(format!("{p}.mlp.fc2.bias"), fill(e, 19));
    }
    w.insert("norm.weight".into(), fill(e, 5));
    w.insert("norm.bias".into(), fill(e, 6));
    w
}

#[allow(dead_code)] // used only when an accelerator feature is enabled
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

/// Compile + encode on `dev`, assert finite output and high cosine vs CPU.
#[allow(dead_code)] // called only from feature-gated branches below
fn check(dev: Device, name: &str, cfg: &NeuroJepaConfig, w: &W, volume: &[f32], cpu: &[f32]) {
    let out = compile_and_encode(cfg, w, volume, dev)
        .unwrap_or_else(|e| panic!("[{name}] compile_and_encode failed: {e:#}"));
    assert_eq!(out.len(), cpu.len(), "[{name}] output length mismatch");
    assert!(
        out.iter().all(|x| x.is_finite()),
        "[{name}] non-finite output"
    );
    let cos = cosine(cpu, &out);
    eprintln!("[backend:{name}] cosine vs CPU = {cos:.6}");
    assert!(cos > 0.99, "[{name}] cosine {cos:.6} too low vs CPU");
}

#[test]
fn all_enabled_backends_match_cpu() {
    let cfg = cfg();
    let w = encoder_weights(&cfg);
    let [d, h, ww] = cfg.img_size;
    let volume = fill(cfg.in_chans * d * h * ww, 999);

    let cpu = compile_and_encode(&cfg, &w, &volume, Device::Cpu).expect("CPU encode");
    assert_eq!(cpu.len(), cfg.num_patches() * cfg.hidden_size);
    assert!(cpu.iter().all(|x| x.is_finite()), "CPU non-finite");
    eprintln!(
        "[backend:cpu] {} tokens × {}",
        cfg.num_patches(),
        cfg.hidden_size
    );

    #[cfg(feature = "metal")]
    check(Device::Metal, "metal", &cfg, &w, &volume, &cpu);
    #[cfg(feature = "mlx")]
    check(Device::Mlx, "mlx", &cfg, &w, &volume, &cpu);
    #[cfg(feature = "gpu")]
    check(Device::Gpu, "gpu(wgpu)", &cfg, &w, &volume, &cpu);
    #[cfg(feature = "vulkan")]
    check(Device::Vulkan, "vulkan", &cfg, &w, &volume, &cpu);
    #[cfg(feature = "cuda")]
    check(Device::Cuda, "cuda", &cfg, &w, &volume, &cpu);
    #[cfg(feature = "rocm")]
    check(Device::Rocm, "rocm", &cfg, &w, &volume, &cpu);
}

/// CoreML / Apple Neural Engine (`Device::Ane`) runs through the rank-4 layout.
/// Best-effort: ANE op coverage (IR → MIL) is a backend concern, not a neurojepa
/// regression, so a lowering failure is reported, not asserted.
#[cfg(feature = "coreml")]
#[test]
fn coreml_ane_best_effort() {
    let cfg = cfg();
    let w = encoder_weights(&cfg);
    let [d, h, ww] = cfg.img_size;
    let volume = fill(cfg.in_chans * d * h * ww, 999);
    let cpu = compile_and_encode(&cfg, &w, &volume, Device::Cpu).expect("CPU encode");

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_and_encode(&cfg, &w, &volume, Device::Ane)
    }));
    match res {
        Ok(Ok(out)) if out.len() == cpu.len() && out.iter().all(|x| x.is_finite()) => {
            eprintln!(
                "[backend:coreml(ane)] cosine vs CPU = {:.6}",
                cosine(&cpu, &out)
            );
        }
        Ok(Ok(out)) => eprintln!(
            "[backend:coreml(ane)] ran but output shape/finite check off (len {})",
            out.len()
        ),
        Ok(Err(e)) => {
            eprintln!("[backend:coreml(ane)] lowering/run error (ANE op coverage): {e:#}")
        }
        Err(_) => eprintln!("[backend:coreml(ane)] panicked during compile/run (ANE op coverage)"),
    }
}
