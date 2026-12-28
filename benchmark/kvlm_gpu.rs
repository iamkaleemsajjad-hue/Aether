//! Standalone KVLM core example for revision 3a8ccb0. No Aether linkage.
//! Usage: kvlm_gpu MODEL.gguf JOB.json DEVICE plain|copy|draft ROUNDS [DRAFT.gguf]
//! Writes JSONL so a failed run retains previous completed observations.

use anyhow::{ensure, Context, Result};
use kvlm_core::{Engine, EngineOptions, Event, GenParams, KvPrecision, SamplingParams, Speculation};
use serde_json::{json, Value};
use std::{env, fs, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(args.len() == 6 || args.len() == 7, "expected model job device mode rounds [draft]");
    let mode = args[4].as_str();
    ensure!(matches!(mode, "plain" | "copy" | "draft"), "unknown mode");
    ensure!((mode == "draft") == (args.len() == 7), "draft model required only in draft mode");
    let repetitions: usize = args[5].parse()?;
    ensure!(repetitions >= 10, "at least ten repetitions required");
    let job: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
    let prompt: Vec<u32> = serde_json::from_value(job["prompt"].clone())?;
    let count = job["labels"].as_array().context("labels array")?.len();
    ensure!(!prompt.is_empty() && count > 0, "empty workload");
    let start = Instant::now();
    let mut engine = Engine::load(&EngineOptions {
        model: args[1].clone().into(),
        draft: args.get(6).map(Into::into),
        device: Some(args[3].parse()?),
        kv: KvPrecision::F16,
        prompts: None,
    }, |_| {})?;
    let gpu = &engine.gpu().info;
    println!("{}", json!({
        "adapter": gpu.name, "backend": format!("{:?}", gpu.backend),
        "driver": gpu.driver, "driver_info": gpu.driver_info,
        "mode": mode, "kv": "f16", "split": engine.is_split(),
        "load_seconds": start.elapsed().as_secs_f64(), "fp32_comparable": false
    }));
    ensure!(engine.context_limit() >= prompt.len() + count, "context insufficient");
    ensure!(engine.has_draft() == (mode == "draft"), "unexpected draft selection");
    let params = GenParams {
        max_tokens: count, ignore_eos: true, skim: false,
        speculation: if mode == "plain" { Speculation::Off } else { Speculation::Adaptive },
        copy_drafts: mode == "copy",
        sampling: SamplingParams::greedy(),
    };
    for trial in 0..repetitions + 2 {
        engine.reset();
        let mut tokens = Vec::new();
        let mut first = None;
        let start = Instant::now();
        let stats = engine.generate(&prompt, &params, |event| {
            if let Event::Tokens { ids, .. } = event {
                if !ids.is_empty() && first.is_none() {
                    first = Some(start.elapsed().as_secs_f64());
                }
                tokens.extend_from_slice(ids);
            }
            true
        })?;
        let elapsed = start.elapsed().as_secs_f64();
        println!("{}", json!({
            "trial": trial, "tag": match trial { 0 => "first", 1 => "warmup", _ => "timed" },
            "ids": tokens, "seconds": elapsed, "first_delivery_s": first,
            "prompt_s": stats.prompt_seconds, "decode_s": stats.decode_seconds,
            "prefill_tokens": stats.prompt_tokens, "cached": stats.cached_tokens,
            "draft_rounds": stats.rounds, "accepted": stats.accepted,
            "copy_rounds": stats.copied, "plain_steps": stats.plain_steps,
            "weight_bytes": stats.memory.weights, "kv_bytes": stats.memory.kv_cache,
            "scratch_bytes": stats.memory.scratch, "draft_bytes": stats.memory.draft_weights
        }));
        ensure!(tokens.len() == count && stats.generated == count, "output length changed");
        ensure!(stats.prompt_tokens == prompt.len() && stats.cached_tokens == 0
                && stats.skimmed_to.is_none(), "unexpected prompt reuse or shortening");
        ensure!(mode != "plain" || stats.rounds == 0, "unexpected speculation");
    }
    Ok(())
}
