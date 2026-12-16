//! Short-lived cache of leaderboard fetches, shared via `AppState`.
//!
//! Tappable leaderboard screens would otherwise hit the data API on every tap.
//! Interior mutability (`tokio::sync::Mutex`) lets `AppState` hold it behind a
//! plain `Arc`. The lock is never held across the network call, so periods
//! don't serialize each other; concurrent misses for one period may both
//! fetch, which is harmless.

// Consumed by the tappable leaderboard screens (Task 11); remove then.
#![allow(dead_code)]

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use reqwest::Client;
use tokio::sync::Mutex;

use super::copy_trader::{LeaderboardDisplay, fetch_leaderboard};

/// Default time-to-live for cached leaderboards.
pub const LEADERBOARD_TTL: Duration = Duration::from_secs(300);

/// Leaderboard time window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Period {
    Day,
    Month,
    All,
}

impl Period {
    /// Value for the data API's `time_period` parameter.
    pub fn as_api(self) -> &'static str {
        match self {
            Self::Day => "DAY",
            Self::Month => "MONTH",
            Self::All => "ALL",
        }
    }

    /// One-letter code used in callback data.
    pub fn code(self) -> &'static str {
        match self {
            Self::Day => "d",
            Self::Month => "m",
            Self::All => "a",
        }
    }

    /// Inverse of [`Period::code`]; `None` for unknown codes.
    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "d" => Some(Self::Day),
            "m" => Some(Self::Month),
            "a" => Some(Self::All),
            _ => None,
        }
    }
}

type Entries = Arc<Vec<LeaderboardDisplay>>;

pub struct LeaderboardCache {
    ttl: Duration,
    entries: Mutex<HashMap<Period, (Instant, Entries)>>,
}

impl LeaderboardCache {
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Cached leaderboard for `period`, fetching from the API on miss/expiry.
    ///
    /// # Errors
    ///
    /// Returns an error if the fetch fails; nothing is cached in that case.
    pub async fn get(&self, http: &Client, period: Period) -> Result<Entries> {
        self.get_with(period, || fetch_leaderboard(http, period.as_api()))
            .await
    }

    /// Like [`get`](Self::get) with an injectable fetch (used by tests).
    ///
    /// # Errors
    ///
    /// Propagates the fetch error.
    pub async fn get_with<F, Fut>(&self, period: Period, fetch: F) -> Result<Entries>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Vec<LeaderboardDisplay>>>,
    {
        {
            let map = self.entries.lock().await;
            if let Some((at, data)) = map.get(&period)
                && at.elapsed() < self.ttl
            {
                return Ok(Arc::clone(data));
            }
        }
        let data = Arc::new(fetch().await?);
        self.entries
            .lock()
            .await
            .insert(period, (Instant::now(), Arc::clone(&data)));
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn period_code_round_trip() {
        for p in [Period::Day, Period::Month, Period::All] {
            assert_eq!(Period::from_code(p.code()), Some(p));
        }
        assert_eq!(Period::Day.as_api(), "DAY");
        assert_eq!(Period::Month.as_api(), "MONTH");
        assert_eq!(Period::All.as_api(), "ALL");
        assert_eq!(Period::Day.code(), "d");
        assert_eq!(Period::Month.code(), "m");
        assert_eq!(Period::All.code(), "a");
        assert_eq!(Period::from_code("x"), None);
    }

    fn row() -> LeaderboardDisplay {
        LeaderboardDisplay {
            rank: 1,
            name: "a".into(),
            pnl: 1.0,
            volume: 2.0,
            wallet: "0xabc".into(),
        }
    }

    #[tokio::test]
    async fn caches_within_ttl_and_refetches_after_expiry() {
        let cache = LeaderboardCache::new(Duration::from_millis(50));
        let calls = AtomicUsize::new(0);
        let fetch = || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(vec![row()])
        };
        cache.get_with(Period::Day, fetch).await.unwrap();
        cache.get_with(Period::Day, fetch).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // A different period is cached separately.
        cache.get_with(Period::All, fetch).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        tokio::time::sleep(Duration::from_millis(80)).await;
        cache.get_with(Period::Day, fetch).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn fetch_error_is_not_cached() {
        let cache = LeaderboardCache::new(Duration::from_secs(60));
        let r = cache
            .get_with(Period::Day, || async { anyhow::bail!("boom") })
            .await;
        assert!(r.is_err());
        let r = cache
            .get_with(Period::Day, || async { Ok(vec![row()]) })
            .await;
        assert_eq!(r.unwrap().len(), 1);
    }
}
