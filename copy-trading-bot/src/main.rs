#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// Thin re-exports of polymarket-common modules so that local code can use
// `crate::data`, `crate::storage`, etc. unchanged.
pub use polymarket_common::data;
pub use polymarket_common::format;
pub use polymarket_common::metrics;
pub use polymarket_common::model;
pub use polymarket_common::pricing;
pub use polymarket_common::signal;
pub use polymarket_common::storage;
// telegram is local so that the commands sub-module is accessible via crate::telegram
mod telegram;

mod config;
mod cycles;
mod live;
mod scanner;
mod state;

use anyhow::Result;
use config::CopyTradingConfig;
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
                .add_directive("copy_trading_bot=info".parse()?),
        )
        // Colour codes only on a TTY — keeps `docker logs` greppable.
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stdout()))
        .with_target(true)
        .init();

    dotenvy::dotenv().ok();

    let cfg = CopyTradingConfig::load()?;
    live::run_live(Arc::new(cfg)).await
}
