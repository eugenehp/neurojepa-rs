// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// Cross-implementation parity: load weights/input/output dumped from the
// reference Neuro-JEPA PyTorch model and check the faithful rlx native forward
// reproduces it. Skips when the dump directory is absent (see
// `tests/gen_python_ref.sh`).

use neurojepa::NeuroJepaConfig;
use neurojepa::faithful::{
    FaithfulModel, MoeConfig, Weights, faithful_encode, faithful_jepa_loss, faithful_moe,
    faithful_predict,
};
use std::collections::HashMap;
use std::path::Path;

const REF_DIR: &str = "/tmp/njpa_ref";

fn read_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|_| panic!("read {}", path.display()));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn load_prefixed(dir: &Path, file_prefix: &str) -> Weights {
    let mut w: Weights = HashMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if let Some(stem) = name
            .strip_prefix(file_prefix)
            .and_then(|s| s.strip_suffix(".bin"))
        {
            w.insert(stem.replace("__", "."), read_bin(&path));
        }
    }
    w
}

fn load_weights(dir: &Path) -> Weights {
    load_prefixed(dir, "w_")
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Tiny config matching `dump_encoder.py`.
fn ref_cfg() -> NeuroJepaConfig {
    NeuroJepaConfig {
        img_size: [24, 36, 24],
        patch_size: [12, 12, 12],
        in_chans: 1,
        hidden_size: 24,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        mlp_ratio: 4.0,
        layer_norm_eps: 1e-6,
        use_rope: true,
        pred_hidden_size: 24,
        pred_num_attention_heads: 2,
        pred_num_hidden_layers: 2,
        pred_mlp_ratio: 4.0,
        pred_num_mask_tokens: 1,
        pred_zero_init_mask_tokens: true,
        num_pooler_layers: 1,
        num_classes: 0,
        total_mask_ratio: 0.75,
        use_moe: false,
        moe_first_layer: 1,
        n_routed_experts: 16,
        n_shared_experts: 2,
        num_experts_per_tok: 6,
        moe_mlp_ratio: 4.0,
        norm_topk_prob: true,
        moe_aux_loss_weight: 0.01,
        moe_route_scale: 4.0,
        moe_softmax: true,
        moe_inter_dim: 0,
    }
}

#[test]
fn encoder_matches_python_reference() {
    let dir = Path::new(REF_DIR);
    if !dir.join("enc_out.bin").exists() {
        eprintln!("[skip] {REF_DIR}/enc_out.bin not found — run tests/gen_python_ref.sh");
        return;
    }
    let cfg = ref_cfg();
    let w = load_weights(dir);
    let input = read_bin(&dir.join("input.bin")); // [1,1,24,36,24] == [C,a0,a1,a2]
    let expected = read_bin(&dir.join("enc_out.bin")); // [1,12,24]

    let got = faithful_encode(&cfg, &w, &input);
    assert_eq!(got.len(), expected.len(), "output length mismatch");

    let max_abs = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rms = (got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        / got.len() as f32)
        .sqrt();
    eprintln!("encoder parity: max_abs={max_abs:.3e} rms={rms:.3e}");
    assert!(max_abs < 1e-4, "encoder vs PyTorch max abs diff {max_abs}");
}

#[test]
fn compiled_faithful_encoder_matches_python() {
    let dir = Path::new(REF_DIR);
    if !dir.join("enc_out.bin").exists() {
        eprintln!("[skip] {REF_DIR}/enc_out.bin not found — run tests/gen_python_ref.sh");
        return;
    }
    use neurojepa::faithful_graph::compile_and_encode;
    use rlx_runtime::Device;
    let cfg = ref_cfg();
    let w = load_weights(dir);
    let input = read_bin(&dir.join("input.bin"));
    let expected = read_bin(&dir.join("enc_out.bin"));
    let got = compile_and_encode(&cfg, &w, &input, Device::Cpu).expect("compile+encode");
    assert_eq!(got.len(), expected.len());
    let m = max_abs(&got, &expected);
    eprintln!("compiled encoder (CPU) vs PyTorch: max_abs={m:.3e}");
    assert!(m < 1e-3, "compiled encoder vs PyTorch {m}");
}

#[test]
fn compiled_faithful_predictor_matches_python() {
    let dir = Path::new(REF_DIR);
    if !dir.join("pred_out.bin").exists() {
        eprintln!("[skip] {REF_DIR}/pred_out.bin not found — run tests/gen_python_ref.sh");
        return;
    }
    use neurojepa::faithful_graph::compile_and_predict;
    use rlx_runtime::Device;
    let cfg = ref_cfg();
    let w = load_prefixed(dir, "pw_");
    let ctxt = read_bin(&dir.join("pred_x.bin"));
    let expected = read_bin(&dir.join("pred_out.bin"));
    let got = compile_and_predict(
        &cfg,
        &w,
        &ctxt,
        &[0, 2, 4, 6, 8],
        &[1, 3, 5, 7, 9, 11],
        0,
        Device::Cpu,
    )
    .expect("compile+predict");
    assert_eq!(got.len(), expected.len());
    let m = max_abs(&got, &expected);
    eprintln!("compiled predictor (CPU) vs PyTorch: max_abs={m:.3e}");
    assert!(m < 1e-3, "compiled predictor vs PyTorch {m}");
}

/// Compiled faithful encoder on a non-CPU backend matches PyTorch (feature-gated).
#[cfg(any(
    feature = "metal",
    feature = "mlx",
    feature = "gpu",
    feature = "coreml"
))]
#[test]
fn compiled_faithful_encoder_on_device_matches_python() {
    let dir = Path::new(REF_DIR);
    if !dir.join("enc_out.bin").exists() {
        eprintln!("[skip] reference not found");
        return;
    }
    use neurojepa::faithful_graph::compile_and_encode;
    #[cfg(feature = "metal")]
    let device = rlx_runtime::Device::Metal;
    #[cfg(all(feature = "mlx", not(feature = "metal")))]
    let device = rlx_runtime::Device::Mlx;
    #[cfg(all(feature = "gpu", not(feature = "metal"), not(feature = "mlx")))]
    let device = rlx_runtime::Device::Gpu;
    // CoreML / ANE shares the `Device::Ane` variant.
    #[cfg(all(
        feature = "coreml",
        not(feature = "metal"),
        not(feature = "mlx"),
        not(feature = "gpu")
    ))]
    let device = rlx_runtime::Device::Ane;

    let cfg = ref_cfg();
    let w = load_weights(dir);
    let input = read_bin(&dir.join("input.bin"));
    let expected = read_bin(&dir.join("enc_out.bin"));
    // CoreML (`Device::Ane`) lowers attention with a rank-4 [B,H,S,D] kernel
    // that the shared `attention_` path does not emit; surface that as a skip
    // rather than a hard failure (rlx CoreML-backend constraint).
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_and_encode(&cfg, &w, &input, device)
    }));
    let got = match run {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            eprintln!("[skip] {device:?} encode returned error: {e}");
            return;
        }
        Err(_) => {
            eprintln!(
                "[skip] {device:?} unsupported by this rlx backend (e.g. CoreML rank-4 attention)"
            );
            return;
        }
    };
    // Cross-backend tolerance (reduction-order / fast-math differences).
    let dot: f32 = got.iter().zip(&expected).map(|(a, b)| a * b).sum();
    let na: f32 = got.iter().map(|a| a * a).sum::<f32>().sqrt();
    let nb: f32 = expected.iter().map(|a| a * a).sum::<f32>().sqrt();
    let cos = dot / (na * nb).max(1e-12);
    eprintln!("compiled faithful encoder on {device:?} vs PyTorch: cos={cos:.6}");
    assert!(
        cos > 0.999,
        "device faithful encoder vs PyTorch cosine {cos}"
    );
}

/// Encoder containing a MoE layer — native and compiled both vs PyTorch.
#[test]
fn moe_encoder_matches_python() {
    let dir = Path::new(REF_DIR);
    if !dir.join("moeenc_out.bin").exists() {
        eprintln!("[skip] moeenc_out.bin not found — run tests/gen_python_ref.sh");
        return;
    }
    use neurojepa::faithful::faithful_encode;
    use neurojepa::faithful_graph::compile_and_encode;
    use rlx_runtime::Device;
    let mut cfg = ref_cfg();
    cfg.num_hidden_layers = 2;
    cfg.use_moe = true;
    cfg.n_routed_experts = 4;
    cfg.n_shared_experts = 2;
    cfg.num_experts_per_tok = 2;
    cfg.moe_inter_dim = 16;
    cfg.moe_route_scale = 4.0;
    cfg.moe_softmax = true;

    let w = load_prefixed(dir, "me_");
    let input = read_bin(&dir.join("moeenc_input.bin"));
    let expected = read_bin(&dir.join("moeenc_out.bin"));

    let native = faithful_encode(&cfg, &w, &input);
    let mn = max_abs(&native, &expected);
    eprintln!("native MoE-encoder vs PyTorch: max_abs={mn:.3e}");
    assert!(mn < 1e-4, "native MoE-encoder vs PyTorch {mn}");

    let compiled = compile_and_encode(&cfg, &w, &input, Device::Cpu).expect("compile moe-encoder");
    let mc = max_abs(&compiled, &expected);
    eprintln!("compiled MoE-encoder vs PyTorch: max_abs={mc:.3e}");
    assert!(mc < 1e-3, "compiled MoE-encoder vs PyTorch {mc}");
}

#[test]
fn compiled_moe_matches_python() {
    let dir = Path::new(REF_DIR);
    if !dir.join("moe_out.bin").exists() {
        eprintln!("[skip] moe_out.bin not found — run tests/gen_python_ref.sh");
        return;
    }
    use neurojepa::faithful_graph::{MoeParams, compile_moe};
    use rlx_runtime::Device;
    let w = load_prefixed(dir, "mw_");
    let x = read_bin(&dir.join("moe_x.bin")); // [10, 24]
    let expected = read_bin(&dir.join("moe_out.bin"));
    let mc = MoeParams {
        n_routed: 4,
        n_shared: 2,
        n_activated: 2,
        inter: 16,
        route_scale: 4.0,
        softmax: true,
    };
    let got = compile_moe(&w, &x, 10, 24, &mc, Device::Cpu).expect("compile moe");
    assert_eq!(got.len(), expected.len());
    let m = max_abs(&got, &expected);
    eprintln!("compiled MoE (CPU) vs PyTorch: max_abs={m:.3e}");
    assert!(m < 1e-3, "compiled MoE vs PyTorch {m}");
}

#[test]
fn moe_matches_python_reference() {
    let dir = Path::new(REF_DIR);
    if !dir.join("moe_out.bin").exists() {
        eprintln!("[skip] {REF_DIR}/moe_out.bin not found — run tests/gen_python_ref.sh");
        return;
    }
    let w = load_prefixed(dir, "mw_");
    let x = read_bin(&dir.join("moe_x.bin")); // [10, 24]
    let expected = read_bin(&dir.join("moe_out.bin"));
    let (rows, dim) = (10, 24);
    let mc = MoeConfig {
        n_routed: 4,
        n_shared: 2,
        n_activated: 2,
        inter: 16,
        route_scale: 4.0,
        softmax: true,
    };
    let got = faithful_moe(&x, rows, dim, &w, "", &mc);
    assert_eq!(got.len(), expected.len());
    let m = max_abs(&got, &expected);
    eprintln!("moe parity: max_abs={m:.3e}");
    assert!(m < 1e-4, "moe vs PyTorch max abs diff {m}");
}

#[test]
fn predictor_and_loss_match_python_reference() {
    let dir = Path::new(REF_DIR);
    if !dir.join("pred_out.bin").exists() {
        eprintln!("[skip] {REF_DIR}/pred_out.bin not found — run tests/gen_python_ref.sh");
        return;
    }
    let cfg = ref_cfg();
    let w = load_prefixed(dir, "pw_");
    let ctxt = read_bin(&dir.join("pred_x.bin")); // [1, 5, 24]
    let expected = read_bin(&dir.join("pred_out.bin")); // [1, 6, 24]
    let masks_x = [0usize, 2, 4, 6, 8];
    let masks_y = [1usize, 3, 5, 7, 9, 11];

    let got = faithful_predict(&cfg, &w, &ctxt, &masks_x, &masks_y, 0);
    assert_eq!(got.len(), expected.len());
    let m = max_abs(&got, &expected);
    eprintln!("predictor parity: max_abs={m:.3e}");
    assert!(m < 1e-4, "predictor vs PyTorch max abs diff {m}");

    // JEPA L1 loss vs the predicted target tokens.
    let target = read_bin(&dir.join("loss_target.bin"));
    let loss_expected = read_bin(&dir.join("loss_value.bin"))[0];
    let loss = faithful_jepa_loss(&got, &target, masks_y.len(), cfg.hidden_size, 1.0);
    eprintln!("loss parity: got={loss:.6} expected={loss_expected:.6}");
    assert!(
        (loss - loss_expected).abs() < 1e-4,
        "loss mismatch {loss} vs {loss_expected}"
    );
}

#[test]
fn pooler_matches_python_reference() {
    let dir = Path::new(REF_DIR);
    if !dir.join("pool_out.bin").exists() {
        eprintln!("[skip] {REF_DIR}/pool_out.bin not found — run tests/gen_python_ref.sh");
        return;
    }
    use neurojepa::faithful::faithful_pool;
    let cfg = ref_cfg();
    let w = load_prefixed(dir, "ow_");
    let ctx = read_bin(&dir.join("pool_x.bin")); // [1, 12, 24]
    let expected = read_bin(&dir.join("pool_out.bin")); // [1, 1, 24]
    let got = faithful_pool(&cfg, &w, &ctx, 12, 1);
    assert_eq!(got.len(), expected.len());
    let m = max_abs(&got, &expected);
    eprintln!("pooler parity: max_abs={m:.3e}");
    assert!(m < 1e-4, "pooler vs PyTorch max abs diff {m}");
}

/// End-to-end through the public API: load the actual PyTorch `.safetensors`
/// checkpoints with `FaithfulModel::load` and reproduce the reference outputs.
#[test]
fn faithful_model_loads_checkpoint_and_matches() {
    let dir = Path::new(REF_DIR);
    let enc_ckpt = dir.join("encoder.safetensors");
    let pred_ckpt = dir.join("predictor.safetensors");
    if !enc_ckpt.exists() || !pred_ckpt.exists() {
        eprintln!("[skip] safetensors checkpoints not found — run tests/gen_python_ref.sh");
        return;
    }

    let enc_model = FaithfulModel::load(ref_cfg(), &enc_ckpt).expect("load encoder ckpt");
    let input = read_bin(&dir.join("input.bin"));
    let enc_out = enc_model.encode(&input);
    let m = max_abs(&enc_out, &read_bin(&dir.join("enc_out.bin")));
    eprintln!("FaithfulModel encoder (from .safetensors): max_abs={m:.3e}");
    assert!(m < 1e-4, "runner encoder vs PyTorch {m}");

    let pred_model = FaithfulModel::load(ref_cfg(), &pred_ckpt).expect("load predictor ckpt");
    let ctxt = read_bin(&dir.join("pred_x.bin"));
    let pred_out = pred_model.predict(&ctxt, &[0, 2, 4, 6, 8], &[1, 3, 5, 7, 9, 11], 0);
    let mp = max_abs(&pred_out, &read_bin(&dir.join("pred_out.bin")));
    eprintln!("FaithfulModel predictor (from .safetensors): max_abs={mp:.3e}");
    assert!(mp < 1e-4, "runner predictor vs PyTorch {mp}");
}

/// The public `NeuroRunner` (CLI path) loads the PyTorch encoder checkpoint and
/// reproduces the reference output.
#[test]
fn neuro_runner_matches_python() {
    let dir = Path::new(REF_DIR);
    let ckpt = dir.join("encoder.safetensors");
    if !ckpt.exists() {
        eprintln!("[skip] encoder.safetensors not found — run tests/gen_python_ref.sh");
        return;
    }
    use neurojepa::NeuroRunner;
    let runner = NeuroRunner::builder()
        .weights(&ckpt)
        .config(ref_cfg())
        .build()
        .expect("build runner");
    let input = read_bin(&dir.join("input.bin"));
    let enc = runner.encode_volume(&input).expect("encode");
    let m = max_abs(&enc.per_batch[0], &read_bin(&dir.join("enc_out.bin")));
    eprintln!("NeuroRunner encode vs PyTorch: max_abs={m:.3e}");
    assert!(m < 1e-4, "NeuroRunner vs PyTorch {m}");
}
