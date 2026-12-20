#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod telegram;

mod backtest;
mod backtest_runner;
mod bayesian;
mod calibration;
mod config;
mod cycles;
mod live;
// model is local so that sidecar and xgb modules are accessible via crate::model
mod execution;
mod model;
mod rules;
mod scanner;
mod state;
mod strategy;

use anyhow::Result;
use config::AppConfig;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    polymarket_common::runtime::init_process("trading_bot=info")?;

    let cmd = std::env::args().nth(1).unwrap_or_default();
    match cmd.as_str() {
        "backtest" => backtest_runner::run().await,
        "test" => {
            let mut cfg = AppConfig::load()?;
            cfg.scan_interval_mins = 2;
            cfg.news_scan_interval_mins = 2;
            live::run_live(Arc::new(cfg)).await
        }
        _ => {
            let cfg = AppConfig::load()?;
            live::run_live(Arc::new(cfg)).await
        }
    }
}
