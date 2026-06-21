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

//! 3-D multi-block mask sampler matching `masks/masking.py` `_MaskGenerator`.
//!
//! Each block scale samples `num_blocks` cuboids with a log-uniform aspect
//! ratio and per-axis depth / spatial scales, marking them as prediction
//! targets, then adjusts the masked fraction to `total_mask_ratio`. The base
//! config combines three scales (coarse → fine); [`MaskSampler::sample_multi`]
//! returns one mask set per scale, while [`MaskSampler::sample`] unions them.
//!
//! Block sampling follows the reference algorithm; exact per-step bit parity is
//! not attempted because the reference draws from the PyTorch RNG.

use super::config::NeuroJepaConfig;

/// Context / target patch indices for one volume.
///
/// `context` and `target` are disjoint flat patch indices into the
/// `grid_d × grid_h × grid_w` token grid; `mask_index` selects which learned
/// predictor mask-token vector to use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeuroMasks {
    /// Flat patch indices visible to the context encoder (unmasked tokens).
    pub context: Vec<usize>,
    /// Flat patch indices to be predicted (masked / target tokens).
    pub target: Vec<usize>,
    /// Index of the learned predictor mask-token vector to apply.
    pub mask_index: usize,
}

/// One block scale (mirrors a `mask:` entry of the pretrain YAML).
#[derive(Debug, Clone, Copy)]
pub struct MaskBlockConfig {
    /// Number of target cuboids sampled at this scale.
    pub num_blocks: usize,
    /// `(min, max)` fraction of the spatial (`axis0 × axis1`) area per block.
    pub spatial_scale: (f32, f32),
    /// `(min, max)` fraction of the depth (`axis2`) extent per block.
    pub depth_scale: (f32, f32),
    /// `(min, max)` log-uniform aspect ratio between the two spatial axes.
    pub aspect_ratio: (f32, f32),
}

/// SplitMix64 — reproducible across runs and backends.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi - lo)
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Multi-block JEPA context/target mask sampler over a 3-D patch grid.
#[derive(Debug, Clone)]
pub struct MaskSampler {
    /// Patch grid (axis0, axis1, axis2) = reference (height, width, depth).
    pub grid_d: usize,
    /// Grid extent along axis1 (reference width).
    pub grid_h: usize,
    /// Grid extent along axis2 (reference depth).
    pub grid_w: usize,
    /// Target fraction of patches marked as prediction targets after adjustment.
    pub total_mask_ratio: f32,
    /// Block scales to sample, applied coarse → fine.
    pub configs: Vec<MaskBlockConfig>,
}

impl MaskSampler {
    /// Three block scales of `pretrain_neurojepa_base.yaml`.
    pub fn from_config(cfg: &NeuroJepaConfig) -> Self {
        Self {
            grid_d: cfg.grid_d(),
            grid_h: cfg.grid_h(),
            grid_w: cfg.grid_w(),
            total_mask_ratio: cfg.total_mask_ratio,
            configs: vec![
                MaskBlockConfig {
                    num_blocks: 32,
                    spatial_scale: (0.0, 0.2),
                    depth_scale: (0.0, 1.0),
                    aspect_ratio: (0.75, 1.5),
                },
                MaskBlockConfig {
                    num_blocks: 16,
                    spatial_scale: (0.2, 0.5),
                    depth_scale: (0.0, 1.0),
                    aspect_ratio: (0.75, 1.5),
                },
                MaskBlockConfig {
                    num_blocks: 4,
                    spatial_scale: (0.5, 0.7),
                    depth_scale: (0.0, 1.0),
                    aspect_ratio: (0.75, 1.5),
                },
            ],
        }
    }

    /// Sample one block size `(d, h, w)` in patch units for block scale `c`.
    fn block_size(&self, rng: &mut Rng, c: &MaskBlockConfig) -> (usize, usize, usize) {
        // Depth (axis2).
        let min_d = c.depth_scale.0.max(1.0 / self.grid_w.max(1) as f32);
        let ds = min_d + rng.unit() * (c.depth_scale.1 - min_d);
        let d = ((self.grid_w as f32 * ds) as usize).clamp(1, self.grid_w);
        // Spatial area (axis0 × axis1).
        let min_s = c
            .spatial_scale
            .0
            .max(1.0 / (self.grid_d * self.grid_h).max(1) as f32);
        let ss = min_s + rng.unit() * (c.spatial_scale.1 - min_s);
        let area = ((self.grid_d * self.grid_h) as f32 * ss).max(1.0) as usize;
        // Log-uniform aspect ratio.
        let (lo, hi) = c.aspect_ratio;
        let ar = if lo > 0.0 && hi > 0.0 {
            (lo.ln() + rng.unit() * (hi.ln() - lo.ln())).exp()
        } else {
            1.0
        };
        let h = ((area as f32 * ar).sqrt().round() as usize).clamp(1, self.grid_d);
        let w = ((area as f32 / ar).sqrt().round() as usize).clamp(1, self.grid_h);
        (d, h, w)
    }

    fn flat(&self, a0: usize, a1: usize, a2: usize) -> usize {
        (a0 * self.grid_h + a1) * self.grid_w + a2
    }

    /// Mark target blocks for a single scale into `masked` (true = target).
    fn paint_blocks(&self, rng: &mut Rng, c: &MaskBlockConfig, masked: &mut [bool]) {
        for _ in 0..c.num_blocks {
            let (d, h, w) = self.block_size(rng, c);
            let top = rng.range(0, self.grid_d - h + 1); // axis0
            let left = rng.range(0, self.grid_h - w + 1); // axis1
            let start = rng.range(0, self.grid_w - d + 1); // axis2
            for a0 in top..top + h {
                for a1 in left..left + w {
                    for a2 in start..start + d {
                        masked[self.flat(a0, a1, a2)] = true;
                    }
                }
            }
        }
    }

    fn finalize(&self, rng: &mut Rng, masked: &mut [bool]) -> NeuroMasks {
        let total = masked.len();
        let want = ((total as f32) * self.total_mask_ratio).round() as usize;
        let want = want.clamp(1, total.saturating_sub(1));
        let mut count = masked.iter().filter(|&&m| m).count();
        // Adjust to the target masked fraction.
        let mut guard = 0usize;
        while count != want && guard < total * 16 {
            let idx = rng.range(0, total);
            if count < want && !masked[idx] {
                masked[idx] = true;
                count += 1;
            } else if count > want && masked[idx] {
                masked[idx] = false;
                count -= 1;
            }
            guard += 1;
        }
        let mut context = Vec::new();
        let mut target = Vec::new();
        for (idx, &m) in masked.iter().enumerate() {
            if m {
                target.push(idx);
            } else {
                context.push(idx);
            }
        }
        NeuroMasks {
            context,
            target,
            mask_index: 0,
        }
    }

    /// One mask set per block scale (the reference uses each scale separately).
    pub fn sample_multi(&self, seed: u64) -> Vec<NeuroMasks> {
        self.configs
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut rng =
                    Rng(seed.wrapping_mul(1_000_003).wrapping_add(i as u64) ^ 0xA5A5_5A5A);
                let mut masked = vec![false; self.grid_d * self.grid_h * self.grid_w];
                self.paint_blocks(&mut rng, c, &mut masked);
                self.finalize(&mut rng, &mut masked)
            })
            .collect()
    }

    /// Union of all block scales adjusted to `total_mask_ratio` (single set).
    pub fn sample(&self, seed: u64) -> NeuroMasks {
        let mut rng = Rng(seed ^ 0xD1B5_4A32_D192_ED03);
        let mut masked = vec![false; self.grid_d * self.grid_h * self.grid_w];
        let configs = self.configs.clone();
        for c in &configs {
            self.paint_blocks(&mut rng, c, &mut masked);
        }
        self.finalize(&mut rng, &mut masked)
    }

    /// Fraction of patches that are targets (`target / (context + target)`).
    pub fn ratio(&self, masks: &NeuroMasks) -> f32 {
        let total = (masks.context.len() + masks.target.len()).max(1);
        masks.target.len() as f32 / total as f32
    }
}
