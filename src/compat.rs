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

//! Vendored model-layer helpers.
//!
//! This crate is standalone and depends only on the published RLX crates
//! (`rlx-ir`, `rlx-runtime`, `rlx-flow`, `rlx-opt`, …) at 0.2.8. The few small
//! helpers it previously imported from the (separately-versioned, not-yet-0.2.8)
//! `rlx-cli` / `rlx-models-core` / `rlx-vjepa2` crates are reproduced here
//! verbatim. Each is a thin wrapper over the published crates, so behaviour —
//! including the bit-exact safetensors weight load — is unchanged.

use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;

use anyhow::{Context, Result, anyhow, bail};
use rlx_runtime::Device;

// ───────────────────────── CLI helpers (from rlx-cli) ─────────────────────────

/// Read the next argv token after a flag (e.g. `--weights path`).
pub fn req(args: &[String], i: &mut usize) -> Result<String> {
    let flag = args[*i].clone();
    *i += 1;
    let v = args
        .get(*i)
        .ok_or_else(|| anyhow!("missing value for {flag}"))?
        .clone();
    *i += 1;
    Ok(v)
}

/// Parse a device alias. Delegates to `FromStr for Device` in `rlx-driver`,
/// which knows every alias (`mps`, `wgpu`, `hip`, …).
pub fn parse_device(s: &str) -> Result<Device> {
    Device::from_str(s).map_err(|e| anyhow!("{e}"))
}

/// Parse a CLI device name and enforce the workspace-wide standard backend set.
pub fn parse_standard_device(family: &str, s: &str) -> Result<Device> {
    let d = parse_device(s)?;
    validate_standard_device(family, d)?;
    Ok(d)
}

// ──────────────── Device policy (from rlx-models-core::device_capabilities) ────

/// Backends every model crate is expected to support when the matching
/// `rlx-runtime` feature is enabled at build time.
pub const STANDARD_DEVICES: &[Device] = &[
    Device::Cpu,
    Device::Metal,
    Device::Mlx,
    Device::Cuda,
    Device::Rocm,
    Device::Gpu,
    Device::Vulkan,
];

/// CLI / help string for `--device`.
pub const STANDARD_DEVICE_NAMES: &str = "cpu|metal|mps|mlx|cuda|rocm|hip|gpu|wgpu|vulkan";

/// True when `device` is in [`STANDARD_DEVICES`].
pub fn is_standard_device(device: Device) -> bool {
    STANDARD_DEVICES.contains(&device)
}

/// Fail fast on exotic runtime devices (TPU, ANE, OpenGL, …).
pub fn validate_standard_device(family: &str, device: Device) -> Result<()> {
    if is_standard_device(device) {
        Ok(())
    } else {
        bail!(
            "{family}: device {device:?} is not supported \
             (use {STANDARD_DEVICE_NAMES})"
        )
    }
}

// ─────────────────── RoPE segment dims (from rlx-vjepa2::config) ───────────────

/// V-JEPA-2 per-axis RoPE segment widths for a given head dimension.
pub fn rope_segment_dims(head_dim: usize) -> (usize, usize, usize) {
    let third = head_dim / 3;
    let seg = 2 * (third / 2);
    (seg, seg, seg)
}

// ──────────────── Weight loading (from rlx-models-core::weight_map) ────────────

/// Map of tensor name → (f32 data, shape).
pub mod weight_map {
    use super::*;

    /// Map of tensor name → (f32 data, shape).
    pub struct WeightMap {
        tensors: HashMap<String, (Vec<f32>, Vec<usize>)>,
    }

    fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    impl WeightMap {
        /// Load weights from a safetensors file. Auto-converts bf16/f16 to f32.
        pub fn from_file(path: &str) -> Result<Self> {
            let data = std::fs::read(path).with_context(|| format!("reading {path}"))?;
            let st = safetensors::SafeTensors::deserialize(&data)
                .with_context(|| "parsing safetensors")?;

            let mut tensors = HashMap::new();
            for (name, view) in st.tensors() {
                let shape: Vec<usize> = view.shape().to_vec();
                let bytes = view.data();
                let f32_data = match view.dtype() {
                    safetensors::Dtype::F32 => bytes_to_f32_vec(bytes),
                    safetensors::Dtype::F16 => bytes
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    safetensors::Dtype::BF16 => bytes
                        .chunks_exact(2)
                        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    safetensors::Dtype::I64 => bytes
                        .chunks_exact(8)
                        .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32)
                        .collect(),
                    safetensors::Dtype::I32 => bytes
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                        .collect(),
                    safetensors::Dtype::C64 => continue,
                    other => bail!("unsupported dtype: {other:?}"),
                };
                tensors.insert(name.to_string(), (f32_data, shape));
            }

            Ok(Self { tensors })
        }

        /// Load and merge every `*.safetensors` file in `dir`.
        pub fn from_safetensors_dir(dir: &Path) -> Result<Self> {
            let mut merged = HashMap::new();
            let mut any = false;
            for entry in std::fs::read_dir(dir).with_context(|| format!("read_dir {dir:?}"))? {
                let path = entry?.path();
                if path.extension().and_then(|s| s.to_str()) != Some("safetensors") {
                    continue;
                }
                any = true;
                let part = Self::from_file(
                    path.to_str()
                        .ok_or_else(|| anyhow!("non-utf8 path {path:?}"))?,
                )?;
                merged.extend(part.tensors);
            }
            if !any {
                bail!("no .safetensors files in {dir:?}");
            }
            Ok(Self { tensors: merged })
        }

        /// Create from pre-built HashMap (for testing without safetensors files).
        pub fn from_tensors(tensors: HashMap<String, (Vec<f32>, Vec<usize>)>) -> Self {
            Self { tensors }
        }

        /// Take a tensor by name (removes from map). Returns (data, shape).
        pub fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
            self.tensors
                .remove(key)
                .ok_or_else(|| anyhow!("weight not found: {key}"))
        }

        /// Check if a key exists.
        pub fn has(&self, key: &str) -> bool {
            self.tensors.contains_key(key)
        }

        /// List all keys.
        pub fn keys(&self) -> impl Iterator<Item = &str> {
            self.tensors.keys().map(|s| s.as_str())
        }

        /// Number of tensors remaining.
        pub fn len(&self) -> usize {
            self.tensors.len()
        }

        /// True when no tensors remain in the map.
        pub fn is_empty(&self) -> bool {
            self.tensors.is_empty()
        }
    }
}

pub use weight_map::WeightMap;

/// Resolve a weights path (file or directory) and load it to an F32 [`WeightMap`].
///
/// Safetensors only — the standalone build does not pull the GGUF stack. The
/// `_gguf_arches` argument is accepted for signature parity with the upstream
/// `rlx-models-core` helper and is ignored.
pub fn load_weight_map(path: impl AsRef<Path>, _gguf_arches: &[&str]) -> Result<WeightMap> {
    let path = path.as_ref();
    if path.is_dir() {
        return WeightMap::from_safetensors_dir(path);
    }
    match path.extension().and_then(|s| s.to_str()) {
        Some("safetensors") => WeightMap::from_file(
            path.to_str()
                .ok_or_else(|| anyhow!("non-utf8 path {path:?}"))?,
        ),
        Some("gguf") => bail!(
            "neurojepa standalone build loads .safetensors only; \
             got GGUF file {path:?}"
        ),
        _ => WeightMap::from_file(
            path.to_str()
                .ok_or_else(|| anyhow!("non-utf8 path {path:?}"))?,
        ),
    }
}

// ──────────────── Compile-profile bridge (from rlx-models-core::flow_bridge) ───

/// Translate an `rlx-flow` [`CompileProfile`](rlx_flow::CompileProfile) plus a
/// target device into runtime [`CompileOptions`](rlx_runtime::CompileOptions).
pub mod flow_bridge {
    use rlx_flow::CompileProfile;
    use rlx_flow::{FusionTargetKind, MixedPrecisionKind, PrecisionKind};
    use rlx_ir::logical_kernel::KernelDispatchConfig;
    use rlx_opt::{FusionOptions, FusionTarget, PrecisionPolicy};
    use rlx_runtime::Device;
    use rlx_runtime::{CompileOptions, Precision, stages};

    fn fusion_target_from_profile(kind: FusionTargetKind) -> Option<FusionTarget> {
        match kind {
            FusionTargetKind::Auto => None,
            FusionTargetKind::Cpu => Some(FusionTarget::Cpu),
            FusionTargetKind::Metal => Some(FusionTarget::Metal),
            FusionTargetKind::Mlx => Some(FusionTarget::Mlx),
            FusionTargetKind::Cuda => Some(FusionTarget::Cuda),
            FusionTargetKind::Rocm => Some(FusionTarget::Rocm),
            FusionTargetKind::Wgpu => Some(FusionTarget::Wgpu),
            FusionTargetKind::Tpu => Some(FusionTarget::Tpu),
        }
    }

    /// Apply tier-1 profile options to runtime compile options.
    pub fn apply_compile_profile(profile: &CompileProfile, opts: &mut CompileOptions) {
        opts.dce = profile.passes.dce;
        opts.constant_folding = profile.passes.constant_folding;
        opts.verbose = profile.passes.verbose;
        opts.assert_fusion_clean = profile.fusion.assert_clean;
        opts.fusion_opts = FusionOptions {
            skip_fusion: profile.fusion.skip,
            unfuse_elementwise_regions: profile.backend.metal.unfuse_regions
                || profile.backend.cpu.unfuse_regions,
            ..FusionOptions::default()
        };
        if let Some(target) = fusion_target_from_profile(profile.fusion.target) {
            opts.fusion_target = Some(target);
        }
        opts.precision = match profile.precision.compute {
            PrecisionKind::F32 => Precision::F32,
            PrecisionKind::F16 => Precision::F16,
            PrecisionKind::Bf16 => Precision::F16,
        };
        opts.policy = match profile.precision.mixed {
            MixedPrecisionKind::None => None,
            MixedPrecisionKind::Auto => Some(PrecisionPolicy::AutoMixed),
        };
    }

    /// Build [`CompileOptions`] from a tier-1 profile + device fusion target.
    pub fn compile_options_from_profile(
        profile: &CompileProfile,
        device: Device,
        kernel_dispatch: KernelDispatchConfig,
    ) -> CompileOptions {
        let mut opts = CompileOptions::new();
        apply_compile_profile(profile, &mut opts);
        opts.kernel_dispatch = kernel_dispatch;
        if opts.fusion_target.is_none() {
            opts.fusion_target = Some(stages::fusion_target_for(device));
        }
        opts
    }

    /// Tier-1 profile + device (no execution variant binding).
    pub fn compile_options_for_profile(profile: &CompileProfile, device: Device) -> CompileOptions {
        compile_options_from_profile(profile, device, KernelDispatchConfig::default())
    }
}
