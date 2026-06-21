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

//! Neuro-JEPA inference CLI.

use crate::compat::{parse_standard_device, req};
use crate::{MaskSampler, NeuroRunner};
use anyhow::{Context, Result, anyhow, bail};
use std::path::PathBuf;

/// Parse argv and run the requested inference: load the checkpoint into a
/// [`NeuroRunner`], encode a volume, and optionally run the predictor / pooler.
pub fn run(args: &[String]) -> Result<()> {
    let mut weights: Option<PathBuf> = None;
    let mut config: Option<PathBuf> = None;
    let mut device = "cpu".to_string();
    let mut batch = 1usize;
    let mut dry = false;
    let mut predict = false;
    let mut pool = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights = Some(req(args, &mut i)?.into()),
            "--config" => config = Some(req(args, &mut i)?.into()),
            "--device" => device = req(args, &mut i)?,
            "--batch" => batch = req(args, &mut i)?.parse().context("--batch: usize")?,
            "--predict" => {
                predict = true;
                i += 1;
            }
            "--pool" => {
                pool = true;
                i += 1;
            }
            "--dry" => {
                dry = true;
                i += 1;
            }
            "--help" | "-h" => {
                eprintln!(
                    "neurojepa --weights <path> [--config <json>] [--device cpu|metal|mlx|cuda] \
                     [--batch N] [--predict] [--pool] [--dry]"
                );
                return Ok(());
            }
            other => bail!("unknown flag: {other}"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights is required"))?;

    eprintln!("[neurojepa] weights={weights:?} config={config:?} device={device} batch={batch}");
    let mut builder = NeuroRunner::builder().weights(&weights).batch(batch);
    if device != "cpu" {
        builder = builder.device(parse_standard_device("neurojepa", &device)?);
    }
    if let Some(cfg) = config {
        builder = builder.config_path(cfg);
    }
    let runner = builder.build()?;
    let cfg = runner.config();
    eprintln!(
        "[neurojepa] loaded — hidden={} layers={} grid={}x{}x{} patches={} moe={} predictor={} pooler={}",
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.grid_d(),
        cfg.grid_h(),
        cfg.grid_w(),
        cfg.num_patches(),
        cfg.use_moe,
        runner.has_predictor(),
        runner.has_pooler()
    );

    if dry {
        eprintln!("[neurojepa] --dry set; skipping forward pass");
        return Ok(());
    }

    let [d, h, w] = cfg.img_size;
    let volume = vec![0.5f32; cfg.in_chans * d * h * w];

    let t0 = std::time::Instant::now();
    let enc = runner.encode_volume(&volume)?;
    eprintln!(
        "[neurojepa] encode in {:?} — batch={} seq={} hidden={}",
        t0.elapsed(),
        enc.per_batch.len(),
        enc.seq,
        enc.hidden
    );

    if predict {
        if !runner.has_predictor() {
            bail!("--predict requested but checkpoint has no predictor weights");
        }
        let masks = MaskSampler::from_config(runner.config()).sample(0);
        let pred = runner.predict(&enc, &masks)?;
        eprintln!(
            "[neurojepa] predictor — target_tokens={} hidden={}",
            pred.num_target, pred.hidden
        );
    }

    if pool {
        if !runner.has_pooler() {
            bail!("--pool requested but checkpoint has no pooler weights");
        }
        let pooled = runner.pool(&enc)?;
        eprintln!(
            "[neurojepa] pooler — embedding_dim={}",
            pooled.embedding.len() / batch.max(1)
        );
        if let Some(logits) = pooled.logits {
            eprintln!("[neurojepa] head outputs len={}", logits.len());
        }
    }

    Ok(())
}
