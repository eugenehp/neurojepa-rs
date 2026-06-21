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

//! Builder-pattern inference runner over the bit-faithful Neuro-JEPA forward.
//!
//! `Device::Cpu` uses the native reference forward (`faithful` module); any
//! other device uses the compiled multi-backend graph (`faithful_graph`). Both
//! reproduce the reference PyTorch model.

use super::config::NeuroJepaConfig;
use super::faithful::FaithfulModel;
use super::masks::NeuroMasks;
use crate::compat::validate_standard_device;
use anyhow::{Result, anyhow};
use rlx_runtime::Device;
use std::path::PathBuf;

/// GGUF architecture aliases accepted for Neuro-JEPA checkpoints.
pub const NEUROJEPA_GGUF_ARCHES: &[&str] = &["neurojepa", "neuro-jepa", "vjepa2", "vjepa"];

/// Encoder output: per-batch token sequences plus their shape.
#[derive(Debug, Clone)]
pub struct NeuroOutput {
    /// One flattened `[seq * hidden]` token sequence per batch element.
    pub per_batch: Vec<Vec<f32>>,
    /// Number of tokens (patches) in each sequence.
    pub seq: usize,
    /// Per-token hidden dimension.
    pub hidden: usize,
}

/// Predictor output: per-batch predicted target tokens plus their shape.
#[derive(Debug, Clone)]
pub struct NeuroPredictOutput {
    /// One flattened `[num_target * hidden]` prediction per batch element.
    pub per_batch: Vec<Vec<f32>>,
    /// Number of target tokens predicted per batch element.
    pub num_target: usize,
    /// Per-token hidden dimension.
    pub hidden: usize,
}

/// Pooler output: pooled embedding and optional classifier logits.
#[derive(Debug, Clone)]
pub struct NeuroPoolOutput {
    /// Concatenated pooled embeddings, one `[hidden]` vector per batch element.
    pub embedding: Vec<f32>,
    /// Classifier logits when a classification head is present, else `None`.
    pub logits: Option<Vec<f32>>,
}

/// Builder for [`NeuroRunner`]; collects weights, config, batch size, and device.
#[derive(Debug, Clone, Default)]
pub struct NeuroRunnerBuilder {
    weights: Option<PathBuf>,
    config: Option<NeuroJepaConfig>,
    config_path: Option<PathBuf>,
    batch: Option<usize>,
    device: Option<Device>,
}

impl NeuroRunnerBuilder {
    /// Set the checkpoint weights path (required).
    pub fn weights<P: Into<PathBuf>>(mut self, p: P) -> Self {
        self.weights = Some(p.into());
        self
    }
    /// Provide the model config directly, overriding `config_path`.
    pub fn config(mut self, cfg: NeuroJepaConfig) -> Self {
        self.config = Some(cfg);
        self
    }
    /// Load the model config from a file (used only if `config` is unset).
    pub fn config_path<P: Into<PathBuf>>(mut self, p: P) -> Self {
        self.config_path = Some(p.into());
        self
    }
    /// Set the batch size (number of replicated outputs); defaults to `1`.
    pub fn batch(mut self, n: usize) -> Self {
        self.batch = Some(n);
        self
    }
    /// Set the execution device; defaults to `Device::Cpu`.
    pub fn device(mut self, d: Device) -> Self {
        self.device = Some(d);
        self
    }

    /// Build the [`NeuroRunner`], loading weights and resolving config/device/batch.
    pub fn build(self) -> Result<NeuroRunner> {
        let weights_path = self
            .weights
            .ok_or_else(|| anyhow!("weights path required (call .weights(...))"))?;
        let cfg = match (self.config, self.config_path) {
            (Some(c), _) => c,
            (_, Some(p)) => NeuroJepaConfig::from_file(&p)?,
            _ => NeuroJepaConfig::vit_base(),
        };
        let device = self.device.unwrap_or(Device::Cpu);
        validate_standard_device("neurojepa", device)?;
        let batch = self.batch.unwrap_or(1);
        let model = FaithfulModel::load(cfg, &weights_path)?;
        Ok(NeuroRunner {
            model,
            batch,
            device,
        })
    }
}

/// Neuro-JEPA runner — encoder (+ optional predictor / pooler).
pub struct NeuroRunner {
    model: FaithfulModel,
    batch: usize,
    device: Device,
}

impl NeuroRunner {
    /// Start a new [`NeuroRunnerBuilder`].
    pub fn builder() -> NeuroRunnerBuilder {
        NeuroRunnerBuilder::default()
    }
    /// The loaded model configuration.
    pub fn config(&self) -> &NeuroJepaConfig {
        &self.model.cfg
    }
    /// The device this runner executes on.
    pub fn device(&self) -> Device {
        self.device
    }
    /// Whether the checkpoint includes JEPA predictor weights.
    pub fn has_predictor(&self) -> bool {
        self.model.has("predictor_embed.weight")
    }
    /// Whether the checkpoint includes attentive pooler weights.
    pub fn has_pooler(&self) -> bool {
        self.model.has("pooler.query_tokens")
            || self.model.has("pooler.cross_attention_block.norm1.weight")
    }

    /// Encode a normalized volume tensor `[C, a0, a1, a2]` (NCDHW f32).
    pub fn encode_volume(&self, volume_ncdhw: &[f32]) -> Result<NeuroOutput> {
        let cfg = &self.model.cfg;
        let [a0, a1, a2] = cfg.img_size;
        let expected = cfg.in_chans * a0 * a1 * a2;
        anyhow::ensure!(
            volume_ncdhw.len() == expected,
            "expected {expected} f32 values for the volume, got {}",
            volume_ncdhw.len()
        );
        let tokens = if self.device == Device::Cpu {
            self.model.encode(volume_ncdhw)
        } else {
            self.model.encode_compiled(volume_ncdhw, self.device)?
        };
        let per_batch = (0..self.batch).map(|_| tokens.clone()).collect();
        Ok(NeuroOutput {
            per_batch,
            seq: cfg.num_patches(),
            hidden: cfg.hidden_size,
        })
    }

    /// Run the JEPA predictor on encoder outputs with context/target masks.
    pub fn predict(&self, enc: &NeuroOutput, masks: &NeuroMasks) -> Result<NeuroPredictOutput> {
        anyhow::ensure!(self.has_predictor(), "checkpoint has no predictor weights");
        let hidden = enc.hidden;
        let mut per_batch = Vec::with_capacity(enc.per_batch.len());
        for tokens in &enc.per_batch {
            let ctxt: Vec<f32> = masks
                .context
                .iter()
                .flat_map(|&i| tokens[i * hidden..(i + 1) * hidden].iter().copied())
                .collect();
            let out = if self.device == Device::Cpu {
                self.model
                    .predict(&ctxt, &masks.context, &masks.target, masks.mask_index)
            } else {
                self.model.predict_compiled(
                    &ctxt,
                    &masks.context,
                    &masks.target,
                    masks.mask_index,
                    self.device,
                )?
            };
            per_batch.push(out);
        }
        Ok(NeuroPredictOutput {
            per_batch,
            num_target: masks.target.len(),
            hidden,
        })
    }

    /// Attentive pooler on encoder tokens (one query token per batch element).
    pub fn pool(&self, enc: &NeuroOutput) -> Result<NeuroPoolOutput> {
        anyhow::ensure!(self.has_pooler(), "checkpoint has no pooler weights");
        let mut embedding = Vec::with_capacity(enc.per_batch.len() * enc.hidden);
        for tokens in &enc.per_batch {
            let pooled = self.model.pool(tokens, enc.seq, 1);
            embedding.extend_from_slice(&pooled);
        }
        Ok(NeuroPoolOutput {
            embedding,
            logits: None,
        })
    }
}
