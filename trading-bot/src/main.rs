#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// Thin re-exports of polymarket-common modules so that local code can use
// `crate::data`, `crate::storage`, etc. unchanged.
pub use polymarket_common::data;
pub use polymarket_common::format;
pub use polymarket_common::metrics;
pub use polymarket_common::pricing;
pub use polymarket_common::signal;
pub use polymarket_common::storage;
// telegram is local so that the commands sub-module is accessible via crate::telegram
mod telegram;

mod backtest;
mod backtest_runner;
mod bayesian;
mod calibration;
mod config;
mod cycles;
mod live;
// model is local so that sidecar and xgb modules are accessible via crate::model
mod model;
mod rules;
mod scanner;
mod strategy;

use anyhow::Result;
use config::AppConfig;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    // ring's provider is deprecated since rustls 0.23.48 (no post-quantum
    // key exchange). Kept on purpose: moving to aws-lc-rs is its own change.
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider()
        .install_default()
        .expect("failed to install rustls CryptoProvider");

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("trading_bot=info".parse()?),
        )
        // Colour codes only on a TTY — keeps `docker logs` greppable.
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stdout()))
        .with_target(true)
        .init();

    dotenvy::dotenv().ok();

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
