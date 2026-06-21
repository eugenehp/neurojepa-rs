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

//! Neuro-JEPA configuration — V-JEPA 2 adapted to volumetric 3-D MRI.
//!
//! The encoder is a 3-D Vision Transformer with a per-axis conv patch embed
//! (depth / height / width), 3-D RoPE, and optional DeepSeek-style
//! Mixture-of-Experts MLP blocks. Field names follow the reference
//! `pretrain_neurojepa_*` configs.

use serde::Deserialize;
use std::path::Path;

pub use crate::compat::rope_segment_dims;

/// Hyperparameters for the Neuro-JEPA model (encoder, predictor, attentive
/// pooler, masking, and optional Mixture-of-Experts).
#[derive(Debug, Clone, Deserialize)]
pub struct NeuroJepaConfig {
    /// Volume size `[depth, height, width]` in voxels.
    #[serde(default = "default_img_size")]
    pub img_size: [usize; 3],
    /// Patch (token) size `[depth, height, width]` in voxels.
    #[serde(default = "default_patch_size")]
    pub patch_size: [usize; 3],
    /// Number of input channels (`1` for single-modality MRI volumes).
    #[serde(default = "default_in_chans")]
    pub in_chans: usize,

    /// Encoder embedding dimension.
    pub hidden_size: usize,
    /// Number of encoder transformer layers.
    pub num_hidden_layers: usize,
    /// Number of encoder attention heads.
    pub num_attention_heads: usize,
    /// Encoder MLP expansion ratio (intermediate size = `hidden_size * mlp_ratio`).
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
    /// Epsilon added to the variance in layer normalization.
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
    /// Whether attention uses 3-D rotary position embeddings (RoPE).
    #[serde(default = "default_true")]
    pub use_rope: bool,

    // Predictor (latent JEPA head).
    /// Predictor embedding dimension.
    #[serde(default = "default_pred_hidden")]
    pub pred_hidden_size: usize,
    /// Number of predictor attention heads.
    #[serde(default = "default_pred_heads")]
    pub pred_num_attention_heads: usize,
    /// Number of predictor transformer layers.
    #[serde(default = "default_pred_layers")]
    pub pred_num_hidden_layers: usize,
    /// Predictor MLP expansion ratio.
    #[serde(default = "default_pred_mlp_ratio")]
    pub pred_mlp_ratio: f64,
    /// Number of distinct learnable mask tokens used by the predictor.
    #[serde(default = "default_pred_mask_tokens")]
    pub pred_num_mask_tokens: usize,
    /// Whether predictor mask tokens are zero-initialized.
    #[serde(default = "default_true")]
    pub pred_zero_init_mask_tokens: bool,

    // Attentive pooler (downstream finetuning).
    /// Number of attentive-pooler transformer layers (downstream finetuning).
    #[serde(default = "default_pooler_layers")]
    pub num_pooler_layers: usize,
    /// Number of output classes for the downstream classification head.
    #[serde(default)]
    pub num_classes: usize,

    // Masking (JEPA pretraining).
    /// Fraction of tokens masked during JEPA pretraining.
    #[serde(default = "default_total_mask_ratio")]
    pub total_mask_ratio: f32,

    // Mixture-of-Experts.
    /// Whether encoder MLP blocks use DeepSeek-style Mixture-of-Experts.
    #[serde(default)]
    pub use_moe: bool,
    /// First transformer layer (inclusive) that uses MoE; layers before this
    /// keep a dense MLP. DeepSeek keeps the first block dense.
    #[serde(default = "default_moe_first_layer")]
    pub moe_first_layer: usize,
    /// Number of routed experts in each MoE layer.
    #[serde(default = "default_n_routed_experts")]
    pub n_routed_experts: usize,
    /// Number of always-active shared experts in each MoE layer.
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: usize,
    /// Number of routed experts selected (top-k) per token.
    #[serde(default = "default_experts_per_tok")]
    pub num_experts_per_tok: usize,
    /// MLP ratio of a single expert (and of each shared expert).
    #[serde(default = "default_moe_mlp_ratio")]
    pub moe_mlp_ratio: f64,
    /// Renormalize the selected top-k gate weights to sum to one.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Weight of the auxiliary load-balance loss during pretraining.
    #[serde(default = "default_aux_loss_weight")]
    pub moe_aux_loss_weight: f32,
    /// Router weight scale applied to the selected gate weights.
    #[serde(default = "default_moe_route_scale")]
    pub moe_route_scale: f32,
    /// Gate scoring: `true` = softmax (no top-k renorm), `false` = sigmoid.
    #[serde(default = "default_true")]
    pub moe_softmax: bool,
    /// Explicit per-expert intermediate size (`0` derives from `moe_mlp_ratio`).
    #[serde(default)]
    pub moe_inter_dim: usize,
}

fn default_moe_route_scale() -> f32 {
    1.0
}

fn default_img_size() -> [usize; 3] {
    [96, 108, 96]
}
fn default_patch_size() -> [usize; 3] {
    [12, 12, 12]
}
fn default_in_chans() -> usize {
    1
}
fn default_mlp_ratio() -> f64 {
    4.0
}
fn default_ln_eps() -> f64 {
    1e-6
}
fn default_true() -> bool {
    true
}
fn default_pred_hidden() -> usize {
    384
}
fn default_pred_heads() -> usize {
    12
}
fn default_pred_layers() -> usize {
    12
}
fn default_pred_mlp_ratio() -> f64 {
    4.0
}
fn default_pred_mask_tokens() -> usize {
    1
}
fn default_pooler_layers() -> usize {
    3
}
fn default_total_mask_ratio() -> f32 {
    0.75
}
fn default_moe_first_layer() -> usize {
    1
}
fn default_n_routed_experts() -> usize {
    16
}
fn default_n_shared_experts() -> usize {
    2
}
fn default_experts_per_tok() -> usize {
    6
}
fn default_moe_mlp_ratio() -> f64 {
    4.0
}
fn default_aux_loss_weight() -> f32 {
    0.01
}

impl NeuroJepaConfig {
    /// Loads a config from a JSON file at `path`.
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let data = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&data)?)
    }

    /// `pretrain_neurojepa_base` — ViT-Base, 96×108×96 volume, 12³ patches.
    pub fn vit_base() -> Self {
        Self {
            img_size: [96, 108, 96],
            patch_size: [12, 12, 12],
            in_chans: 1,
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            mlp_ratio: 4.0,
            layer_norm_eps: 1e-6,
            use_rope: true,
            pred_hidden_size: 384,
            pred_num_attention_heads: 12,
            pred_num_hidden_layers: 12,
            pred_mlp_ratio: 4.0,
            pred_num_mask_tokens: 1,
            pred_zero_init_mask_tokens: true,
            num_pooler_layers: 3,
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
            moe_inter_dim: 384,
        }
    }

    /// ViT-Tiny preset (`hidden_size` 192, 3 heads).
    pub fn vit_tiny() -> Self {
        Self {
            hidden_size: 192,
            num_hidden_layers: 12,
            num_attention_heads: 3,
            pred_hidden_size: 96,
            pred_num_attention_heads: 3,
            ..Self::vit_base()
        }
    }

    /// ViT-Small preset (`hidden_size` 384, 6 heads).
    pub fn vit_small() -> Self {
        Self {
            hidden_size: 384,
            num_hidden_layers: 12,
            num_attention_heads: 6,
            pred_hidden_size: 192,
            pred_num_attention_heads: 6,
            ..Self::vit_base()
        }
    }

    /// ViT-Large preset (`hidden_size` 1024, 24 layers, 16 heads).
    pub fn vit_large() -> Self {
        Self {
            hidden_size: 1024,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            pred_hidden_size: 512,
            pred_num_attention_heads: 16,
            ..Self::vit_base()
        }
    }

    /// ViT-Huge preset (`hidden_size` 1280, 32 layers, 16 heads).
    pub fn vit_huge() -> Self {
        Self {
            hidden_size: 1280,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            pred_hidden_size: 640,
            pred_num_attention_heads: 16,
            ..Self::vit_base()
        }
    }

    /// ViT-Giant preset (`hidden_size` 1408, 40 layers, 22 heads).
    pub fn vit_giant() -> Self {
        Self {
            hidden_size: 1408,
            num_hidden_layers: 40,
            num_attention_heads: 22,
            pred_hidden_size: 384,
            pred_num_attention_heads: 12,
            ..Self::vit_base()
        }
    }

    /// Encoder per-head dimension (`hidden_size / num_attention_heads`).
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
    /// Predictor per-head dimension (`pred_hidden_size / pred_num_attention_heads`).
    pub fn pred_head_dim(&self) -> usize {
        self.pred_hidden_size / self.pred_num_attention_heads
    }

    /// Encoder MLP intermediate size (`hidden_size * mlp_ratio`).
    pub fn intermediate_size(&self) -> usize {
        (self.hidden_size as f64 * self.mlp_ratio) as usize
    }
    /// Predictor MLP intermediate size (`pred_hidden_size * pred_mlp_ratio`).
    pub fn pred_intermediate_size(&self) -> usize {
        (self.pred_hidden_size as f64 * self.pred_mlp_ratio) as usize
    }
    /// Attentive-pooler MLP intermediate size (same as the encoder's).
    pub fn pooler_intermediate_size(&self) -> usize {
        self.intermediate_size()
    }
    /// Intermediate size of a single routed / shared expert FFN.
    pub fn moe_intermediate_size(&self) -> usize {
        if self.moe_inter_dim > 0 {
            self.moe_inter_dim
        } else {
            (self.hidden_size as f64 * self.moe_mlp_ratio) as usize
        }
    }

    /// Number of patches along the depth axis (`img_size[0] / patch_size[0]`).
    pub fn grid_d(&self) -> usize {
        self.img_size[0] / self.patch_size[0]
    }
    /// Number of patches along the height axis (`img_size[1] / patch_size[1]`).
    pub fn grid_h(&self) -> usize {
        self.img_size[1] / self.patch_size[1]
    }
    /// Number of patches along the width axis (`img_size[2] / patch_size[2]`).
    pub fn grid_w(&self) -> usize {
        self.img_size[2] / self.patch_size[2]
    }
    /// Total number of patch tokens (`grid_d * grid_h * grid_w`).
    pub fn num_patches(&self) -> usize {
        self.grid_d() * self.grid_h() * self.grid_w()
    }

    /// Whether transformer layer `i` runs the MoE MLP.
    pub fn is_moe_layer(&self, i: usize) -> bool {
        self.use_moe && i >= self.moe_first_layer
    }

    /// Per-axis (depth, height, width) RoPE dimensions for the encoder head.
    pub fn rope_segment_dims(&self) -> (usize, usize, usize) {
        rope_segment_dims(self.head_dim())
    }
    /// Per-axis (depth, height, width) RoPE dimensions for the predictor head.
    pub fn pred_rope_segment_dims(&self) -> (usize, usize, usize) {
        rope_segment_dims(self.pred_head_dim())
    }
}
