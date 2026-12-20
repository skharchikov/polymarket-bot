//! Postgres integration tests for storage (placement accounting, reports).
//!
//! Ignored by default. Run against a disposable server:
//!   TEST_DATABASE_URL=postgres://postgres:pg@127.0.0.1:55432/postgres \
//!     cargo test -p polymarket-common --test storage_pg -- --ignored
//! Each run creates (and leaves behind) a fresh database with all migrations.

use polymarket_common::storage::portfolio::{BetSide, CopyRef, NewBet};
use polymarket_common::storage::postgres::PgPortfolio;
use sqlx::PgPool;

async fn fresh_portfolio() -> PgPortfolio {
    let admin_url = std::env::var("TEST_DATABASE_URL")
        .expect("set TEST_DATABASE_URL to run Postgres integration tests");
    let admin = PgPool::connect(&admin_url).await.unwrap();
    let db = format!(
        "pmbot_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    // `db` is built from the pid and a timestamp only: no external input.
    sqlx::query(sqlx::AssertSqlSafe(format!("CREATE DATABASE {db}")))
        .execute(&admin)
        .await
        .unwrap();
    let base = admin_url.rsplit_once('/').unwrap().0;
    let pool = PgPool::connect(&format!("{base}/{db}")).await.unwrap();
    let p = PgPortfolio::new(pool).await.unwrap();
    p.run_migrations().await.unwrap();
    p.init_strategy_bankrolls(&["balanced".to_string(), "copy:alice".to_string()], 100.0)
        .await
        .unwrap();
    p
}

fn bet(strategy: &str, market: &str, copy: bool) -> NewBet {
    NewBet {
        market_id: market.to_string(),
        question: "Q?".to_string(),
        side: BetSide::No,
        entry_price: 0.4,
        slipped_price: 0.41,
        shares: 24.39,
        cost: 10.0,
        fee: 0.5,
        estimated_prob: 0.6,
        confidence: 0.5,
        edge: 0.2,
        kelly_size: 0.1,
        reasoning: "r".to_string(),
        end_date: None,
        context: None,
        strategy: strategy.to_string(),
        source: if copy { "copy_trade" } else { "xgboost" }.to_string(),
        url: String::new(),
        event_slug: None,
        features: None,
        copy_ref: copy.then(|| CopyRef {
            trader: "alice".to_string(),
            wallet: "0xa".to_string(),
            price: 0.4,
            size_usd: 50.0,
            rank: None,
            pnl: None,
        }),
        category: None,
    }
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn ml_bet_debits_strategy_and_global() {
    let p = fresh_portfolio().await;
    let global0 = p.bankroll().await.unwrap();
    let sig0 = p.signals_sent_today().await.unwrap();

    p.place_bet(&bet("balanced", "m1", false)).await.unwrap();

    assert!((p.strategy_bankroll("balanced").await.unwrap() - 89.5).abs() < 1e-9);
    assert!((p.bankroll().await.unwrap() - (global0 - 10.5)).abs() < 1e-9);
    assert_eq!(p.strategy_signals_today("balanced").await.unwrap(), 1);
    assert_eq!(p.signals_sent_today().await.unwrap(), sig0 + 1);
    assert!((p.strategy_bankroll("copy:alice").await.unwrap() - 100.0).abs() < 1e-9);
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn copy_bet_never_touches_global() {
    let p = fresh_portfolio().await;
    let global0 = p.bankroll().await.unwrap();
    let sig0 = p.signals_sent_today().await.unwrap();

    p.place_bet(&bet("copy:alice", "m2", true)).await.unwrap();

    assert!((p.strategy_bankroll("copy:alice").await.unwrap() - 89.5).abs() < 1e-9);
    assert_eq!(p.strategy_signals_today("copy:alice").await.unwrap(), 1);
    assert!((p.bankroll().await.unwrap() - global0).abs() < 1e-9);
    assert_eq!(p.signals_sent_today().await.unwrap(), sig0);
    let open = p.open_bets().await.unwrap();
    assert_eq!(open.len(), 1);
    assert_eq!(open[0].copy_ref.as_ref().unwrap().trader, "alice");
}

#[tokio::test]
#[ignore = "needs TEST_DATABASE_URL"]
async fn reports_render_from_live_queries() {
    let p = fresh_portfolio().await;
    assert_eq!(
        p.brier_summary().await.unwrap(),
        "🎯 <b>Model Accuracy</b>\n\nNo resolved predictions yet."
    );
    p.place_bet(&bet("balanced", "m3", false)).await.unwrap();
    let daily = p.daily_summary().await.unwrap();
    assert!(
        daily.starts_with("📊 <b>Daily Portfolio Report</b>"),
        "{daily}"
    );
    assert!(daily.contains("Total bets: 1\n"), "{daily}");
    assert!(daily.contains("Open: 1 (€10.00 exposed)"), "{daily}");
}

#[tokio::test]
#[ignore]
async fn unfollow_ignores_wallet_case_and_reports_whether_it_did_anything() {
    let p = fresh_portfolio().await;
    let stored = "0xAbCdEf7890abcdef1234567890abcdef12345678";
    p.add_followed_trader(stored, Some("bob"), "manual", None, None, None)
        .await
        .unwrap();
    assert!(p.deactivate_trader(&stored.to_lowercase()).await.unwrap());
    assert!(p.get_active_traders().await.unwrap().is_empty());
    assert!(!p.deactivate_trader(stored).await.unwrap());
}
