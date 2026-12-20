//! Polymarket HTTP client: the one place that knows Gamma and CLOB URLs.
//!
//! Cheap to clone (wraps a `reqwest::Client`, which is an `Arc`). Each bot
//! builds one per timeout budget and passes it to whatever needs market data.

use std::time::Duration;

use anyhow::{Context, Result};
use reqwest::Client;
use serde::de::DeserializeOwned;

use crate::data::models::{GammaMarket, PriceHistoryResponse, PriceTick};

pub const GAMMA_API: &str = "https://gamma-api.polymarket.com";
pub const CLOB_API: &str = "https://clob.polymarket.com";
pub const DATA_API: &str = "https://data-api.polymarket.com/v2";

/// Page size for paged Gamma market listings.
const PAGE_SIZE: usize = 100;

/// One price level of a CLOB order book. Unparseable numbers read as 0.0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BookLevel {
    pub price: f64,
    pub size: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct OrderBook {
    pub bids: Vec<BookLevel>,
    pub asks: Vec<BookLevel>,
}

#[derive(Clone)]
pub struct PolymarketClient {
    http: Client,
    gamma: String,
    clob: String,
}

impl PolymarketClient {
    /// Client against the production endpoints with a per-request timeout.
    pub fn new(timeout: Duration) -> Result<Self> {
        let http = Client::builder()
            .timeout(timeout)
            .build()
            .context("failed to build Polymarket HTTP client")?;
        Ok(Self::with_base_urls(http, GAMMA_API, CLOB_API))
    }

    /// Client against custom base URLs (tests, proxies).
    pub fn with_base_urls(http: Client, gamma: &str, clob: &str) -> Self {
        Self {
            http,
            gamma: gamma.trim_end_matches('/').to_string(),
            clob: clob.trim_end_matches('/').to_string(),
        }
    }

    async fn get_json<T: DeserializeOwned>(&self, url: &str, what: &str) -> Result<T> {
        let text = self.http.get(url).send().await?.text().await?;
        serde_json::from_str(&text).with_context(|| format!("failed to parse {what}"))
    }

    /// `/markets/{id}`. Note: this endpoint omits the `events` array.
    pub async fn market(&self, market_id: &str) -> Result<GammaMarket> {
        let url = format!("{}/markets/{market_id}", self.gamma);
        self.get_json(&url, &format!("market {market_id}")).await
    }

    /// `/markets?id={id}`, which includes the `events` array.
    pub async fn market_with_events(&self, market_id: &str) -> Result<GammaMarket> {
        let url = format!("{}/markets?id={market_id}", self.gamma);
        let markets: Vec<GammaMarket> = self.get_json(&url, &format!("market {market_id}")).await?;
        markets
            .into_iter()
            .next()
            .with_context(|| format!("market {market_id} not found"))
    }

    pub async fn market_by_slug(&self, slug: &str) -> Result<GammaMarket> {
        let url = format!("{}/markets?slug={slug}", self.gamma);
        let markets: Vec<GammaMarket> = self.get_json(&url, &format!("market slug={slug}")).await?;
        markets
            .into_iter()
            .next()
            .with_context(|| format!("market slug={slug} not found"))
    }

    /// `Some(true)` if YES won, `Some(false)` if NO won, `None` while open.
    pub async fn resolution(&self, market_id: &str) -> Result<Option<bool>> {
        Ok(self.market(market_id).await?.resolved_yes())
    }

    /// Current YES price of one market.
    pub async fn yes_price(&self, market_id: &str) -> Result<Option<f64>> {
        Ok(self.market(market_id).await?.yes_price())
    }

    /// Current YES prices, fetched concurrently, aligned with `market_ids`.
    /// Any failed lookup is `None`.
    pub async fn yes_prices(&self, market_ids: &[&str]) -> Vec<Option<f64>> {
        let futs = market_ids
            .iter()
            .map(|id| async move { self.yes_price(id).await.ok().flatten() });
        futures_util::future::join_all(futs).await
    }

    /// Public Polymarket URL of a bet's market, or `None` when Gamma gives
    /// no event slug (or the lookup fails).
    pub async fn bet_url(&self, market_id: &str) -> Option<String> {
        let m = self.market(market_id).await.ok()?;
        m.event_slug()?;
        Some(m.polymarket_url())
    }

    /// Open, active markets ordered by volume, paged until a short page or
    /// until at least `max` markets have been collected.
    pub async fn active_markets(&self, max: usize) -> Result<Vec<GammaMarket>> {
        let mut all = Vec::new();
        let mut offset = 0;
        loop {
            let url = format!(
                "{}/markets?closed=false&active=true&limit={PAGE_SIZE}&offset={offset}&order=volumeNum&ascending=false",
                self.gamma
            );
            let resp = self.http.get(&url).send().await.map_err(|e| {
                tracing::warn!(
                    err = format!("{e:#}"),
                    offset,
                    is_timeout = e.is_timeout(),
                    is_connect = e.is_connect(),
                    "Gamma API request failed"
                );
                e
            })?;
            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                tracing::warn!(
                    status = %status,
                    offset,
                    body = &body[..body.len().min(200)],
                    "Gamma API error response"
                );
                anyhow::bail!("Gamma API returned {status} at offset {offset}");
            }
            let text = resp.text().await?;
            let page: Vec<GammaMarket> = serde_json::from_str(&text).with_context(|| {
                format!(
                    "failed to parse gamma markets (first 200 chars): {}",
                    &text[..text.len().min(200)]
                )
            })?;

            let count = page.len();
            all.extend(page);
            if count < PAGE_SIZE || all.len() >= max {
                break;
            }
            offset += count;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok(all)
    }

    /// One page of closed markets, most recently updated first.
    pub async fn closed_markets_page(
        &self,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<GammaMarket>> {
        let url = format!(
            "{}/markets?closed=true&limit={limit}&offset={offset}&order=updatedAt&ascending=false",
            self.gamma
        );
        let markets: Vec<GammaMarket> = self
            .http
            .get(&url)
            .send()
            .await?
            .json()
            .await
            .context("failed to parse closed markets page")?;
        Ok(markets)
    }

    /// Full CLOB price history of a token. `fidelity_mins` sets tick spacing;
    /// `None` leaves it to the API default.
    pub async fn price_history(
        &self,
        token_id: &str,
        fidelity_mins: Option<u32>,
    ) -> Result<Vec<PriceTick>> {
        let mut url = format!(
            "{}/prices-history?market={token_id}&interval=max",
            self.clob
        );
        if let Some(f) = fidelity_mins {
            url.push_str(&format!("&fidelity={f}"));
        }
        let resp: PriceHistoryResponse = self
            .http
            .get(&url)
            .send()
            .await?
            .json()
            .await
            .context("failed to parse price history")?;
        Ok(resp.history)
    }

    pub async fn order_book(&self, token_id: &str) -> Result<OrderBook> {
        let url = format!("{}/book?token_id={token_id}", self.clob);
        let resp: serde_json::Value = self
            .http
            .get(&url)
            .send()
            .await?
            .json()
            .await
            .context("failed to parse order book")?;
        Ok(OrderBook {
            bids: levels(&resp["bids"]),
            asks: levels(&resp["asks"]),
        })
    }
}

fn levels(v: &serde_json::Value) -> Vec<BookLevel> {
    let num = |x: &serde_json::Value| {
        x.as_str()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    v.as_array()
        .map(|a| {
            a.iter()
                .map(|l| BookLevel {
                    price: num(&l["price"]),
                    size: num(&l["size"]),
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests;
