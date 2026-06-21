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

//! Host-side per-axis 3-D patch embedding and volume normalization.
//!
//! Unlike the square-spatial V-JEPA 2 video embed, MRI volumes are embedded
//! with an independent kernel/stride per axis `[depth, height, width]`.

use anyhow::{Result, ensure};

/// Conv3d patch-embed weights (PyTorch `patch_embed.proj`).
#[derive(Clone)]
pub struct PatchEmbedWeights {
    /// Conv3d kernel in PyTorch order `[oc, ic, kd, kh, kw]`, flattened.
    pub proj_w: Vec<f32>,
    /// Per-output-channel bias (length `embed_dim`).
    pub proj_b: Vec<f32>,
    /// Output channels — the encoder hidden size.
    pub embed_dim: usize,
    /// Input channels of the volume (e.g. 1 for single-modality MRI).
    pub in_chans: usize,
    /// Per-axis patch size `[pd, ph, pw]`.
    pub patch: [usize; 3],
}

/// Per-volume z-score over the foreground (non-zero) voxels of an NCDHW tensor.
///
/// Background voxels (exactly zero, common after skull-stripping) are excluded
/// from the mean/std so the contrast statistics are not washed out by padding.
pub fn normalize_volume(volume_ncdhw: &[f32], in_chans: usize) -> Vec<f32> {
    let per_chan = volume_ncdhw.len() / in_chans.max(1);
    let mut out = volume_ncdhw.to_vec();
    for c in 0..in_chans {
        let chan = &mut out[c * per_chan..(c + 1) * per_chan];
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for &v in chan.iter() {
            if v != 0.0 {
                sum += v as f64;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let mean = sum / count as f64;
        let mut var = 0.0f64;
        for &v in chan.iter() {
            if v != 0.0 {
                let d = v as f64 - mean;
                var += d * d;
            }
        }
        let std = (var / count as f64).sqrt().max(1e-6);
        for v in chan.iter_mut() {
            if *v != 0.0 {
                *v = ((*v as f64 - mean) / std) as f32;
            }
        }
    }
    out
}

/// Per-axis 3-D conv patch embedding: input `[C, D, H, W]` → tokens `[seq, embed]`.
pub fn conv3d_patch_embed(
    patch: &PatchEmbedWeights,
    volume_ncdhw: &[f32],
    depth: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let c = patch.in_chans;
    let [pd, ph, pw] = patch.patch;
    let e = patch.embed_dim;
    ensure!(
        volume_ncdhw.len() == c * depth * height * width,
        "volume tensor size mismatch"
    );
    ensure!(
        depth.is_multiple_of(pd) && height.is_multiple_of(ph) && width.is_multiple_of(pw),
        "volume dims must be divisible by patch size"
    );

    let d_out = depth / pd;
    let h_out = height / ph;
    let w_out = width / pw;
    let seq = d_out * h_out * w_out;
    let mut tokens = vec![0f32; seq * e];

    let plane = height * width;
    let vol = depth * plane;
    let kvol = c * pd * ph * pw;

    for od in 0..d_out {
        for oh in 0..h_out {
            for ow in 0..w_out {
                let tok = (od * h_out + oh) * w_out + ow;
                for oc in 0..e {
                    let mut acc = patch.proj_b[oc];
                    for ic in 0..c {
                        for kd in 0..pd {
                            for kh in 0..ph {
                                for kw in 0..pw {
                                    let id = od * pd + kd;
                                    let ih = oh * ph + kh;
                                    let iw = ow * pw + kw;
                                    let in_idx = ic * vol + id * plane + ih * width + iw;
                                    let w_idx = oc * kvol
                                        + ic * (pd * ph * pw)
                                        + kd * (ph * pw)
                                        + kh * pw
                                        + kw;
                                    acc += patch.proj_w[w_idx] * volume_ncdhw[in_idx];
                                }
                            }
                        }
                    }
                    tokens[tok * e + oc] = acc;
                }
            }
        }
    }
    Ok(tokens)
}
