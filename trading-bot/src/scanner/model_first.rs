//! Model-first pipeline: score all eligible markets with the model sidecar, gate.

use anyhow::Result;
use std::time::Duration;

use polymarket_common::signal::SignalSource;

use crate::bayesian::{self, BayesianEstimate};
use crate::model::features::{MarketFeatures, OrderBookStats};
use crate::rules::{GateInput, gate};
use polymarket_common::data::models::{GammaMarket, PriceTick};
use polymarket_common::storage::portfolio::{BetContext, BetSide};
use polymarket_common::storage::postgres::RejectedSignal;

use super::news::{NewsMatch, dedup_news};

use super::live::{LiveScanner, parse_days_to_expiry};
use super::signal::{ScanResult, Signal};

impl LiveScanner {
    /// MODEL-FIRST funnel: XGBoost on all markets → rank → top N → enrich with news.
    pub(super) async fn scan_model_first(
        &self,
        eligible: &[GammaMarket],
        _seen_headlines: &mut std::collections::HashSet<String>,
        markets_scanned: usize,
    ) -> Result<ScanResult> {
        let top_n = self.cfg.max_model_candidates;
        let use_sidecar = self.sidecar.is_some();

        tracing::info!(
            count = eligible.len(),
            source = if use_sidecar {
                "ensemble sidecar"
            } else {
                "local XGBoost"
            },
            "Running ML model on all eligible markets"
        );

        struct ModelCandidate {
            market: GammaMarket,
            current_price: f64,
            ml_prob: f64,
            ml_conf: f64,
            history: Vec<PriceTick>,
            book_stats: OrderBookStats,
            /// Model score for ranking: |edge| * confidence
            score: f64,
            /// Typed feature struct — used for re-prediction and online learning (ADR 004).
            features: MarketFeatures,
        }

        type MarketDataEntry = (GammaMarket, f64, Vec<PriceTick>, MarketFeatures);

        // Collect features and histories for all markets
        let mut market_data: Vec<MarketDataEntry> = Vec::new();
        for market in eligible {
            let current_price = market.yes_price().unwrap_or(0.0);
            let token_id = match market.yes_token_id() {
                Some(t) => t,
                None => continue,
            };

            tokio::time::sleep(Duration::from_millis(50)).await;
            let history = self
                .fetch_price_history(&token_id)
                .await
                .unwrap_or_default();

            let features = MarketFeatures::from_market_and_history(market, current_price, &history);
            market_data.push((market.clone(), current_price, history, features));
        }

        // Batch predict via sidecar or per-item XGBoost
        let batch_items: Vec<(MarketFeatures, f64)> = market_data
            .iter()
            .map(|(_, price, _, features)| (features.clone(), *price))
            .collect();
        let predictions = self.predict_batch(&batch_items).await;

        let mut scored: Vec<ModelCandidate> = Vec::new();
        for ((market, current_price, history, features), pred) in
            market_data.into_iter().zip(predictions)
        {
            let (ml_prob, ml_conf) = match pred {
                Some(p) => p,
                None => continue,
            };

            let edge = (ml_prob - current_price).abs();
            let score = edge * ml_conf;

            scored.push(ModelCandidate {
                market,
                current_price,
                ml_prob,
                ml_conf,
                history,
                book_stats: OrderBookStats::default(),
                score,
                features,
            });
        }

        // Rank by model score descending
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        tracing::info!(
            total = scored.len(),
            top_score = scored
                .first()
                .map(|c| format!("{:.3}", c.score))
                .unwrap_or_default(),
            "XGBoost scored all markets"
        );

        // Step 3: Take top N, check liquidity
        let mut candidates: Vec<ModelCandidate> = Vec::new();
        for mut c in scored.into_iter().take(top_n * 2) {
            let token_id = match c.market.yes_token_id() {
                Some(t) => t,
                None => continue,
            };

            tokio::time::sleep(Duration::from_millis(50)).await;
            let book_stats = self
                .fetch_order_book_stats(&token_id)
                .await
                .unwrap_or_default();
            if book_stats.depth < self.cfg.min_book_depth {
                tracing::debug!(
                    market = %c.market.question,
                    depth = format_args!("${:.0}", book_stats.depth),
                    "Skipping — thin book"
                );
                continue;
            }
            c.book_stats = book_stats;
            candidates.push(c);
            if candidates.len() >= top_n {
                break;
            }
        }

        if candidates.is_empty() {
            tracing::info!("No model candidates passed liquidity filter");
            return Ok(ScanResult {
                signals: Vec::new(),
                rejections: Vec::new(),
                markets_scanned,
                news_total: 0,
                news_new: 0,
                news_matched: 0,
                llm_assessed: 0,
                source_counts: Vec::new(),
            });
        }

        tracing::info!(
            count = candidates.len(),
            "Top model candidates passed liquidity"
        );

        // Step 4: Optionally fetch news and match to top candidates (Telegram context only).
        // News has no effect on model predictions — disable via NEWS_ENABLED=false to save
        // RSS + OpenAI embedding costs when running with a model sidecar.
        let (news_total, news_new, news_matched, news_by_market) = if self.cfg.news_enabled {
            let (mut news, _source_counts) = self.news.fetch_all().await;
            let news_total = news.len();

            let freshness_cutoff = chrono::Utc::now() - chrono::Duration::hours(4);
            news.retain(|item| {
                item.published
                    .map(|p| p >= freshness_cutoff)
                    .unwrap_or(true)
            });
            dedup_news(&mut news);
            let news_new = news.len();

            let candidate_markets: Vec<GammaMarket> =
                candidates.iter().map(|c| c.market.clone()).collect();
            let news_matches = if !news.is_empty() {
                self.news
                    .match_to_markets(&news, &candidate_markets)
                    .await
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let news_matched = news_matches.len();
            let mut by_market: std::collections::HashMap<String, NewsMatch> =
                std::collections::HashMap::new();
            for nm in news_matches {
                by_market.insert(nm.market.market_id.clone(), nm);
            }
            tracing::info!(
                news_total,
                news_new,
                news_matched,
                "News fetched and matched"
            );
            (news_total, news_new, news_matched, by_market)
        } else {
            tracing::debug!("News disabled (NEWS_ENABLED=false) — skipping fetch");
            (0, 0, 0, std::collections::HashMap::new())
        };
        let source_counts: Vec<(String, usize)> = Vec::new();
        let news_by_market = &news_by_market;

        // Step 5: Build signals from model candidates + optional news boost
        let mut signals = Vec::new();
        let mut rejections = Vec::new();

        for c in &candidates {
            let now = chrono::Utc::now();

            // Check if we have matched news for this market
            let (news_count, best_news_score, avg_news_age_hours, matched_news) =
                if let Some(nm) = news_by_market.get(&c.market.market_id) {
                    let age = if nm.news.is_empty() {
                        0.0
                    } else {
                        let total: f64 = nm
                            .news
                            .iter()
                            .map(|n| {
                                n.published
                                    .map(|p| (now - p).num_minutes() as f64 / 60.0)
                                    .unwrap_or(4.0)
                            })
                            .sum();
                        total / nm.news.len() as f64
                    };
                    (nm.news.len(), nm.relevance_score, age, nm.news.clone())
                } else {
                    (0, 0.0, 0.0, Vec::new())
                };

            // Re-run model with news + order book features
            let (ml_prob, ml_conf, signal_features) = if news_count > 0 {
                let features = MarketFeatures::from_market_and_news(
                    &c.market,
                    c.current_price,
                    &c.history,
                    news_count,
                    best_news_score,
                    avg_news_age_hours,
                );
                match self.predict(&features, c.current_price).await {
                    Some(p) => (p.0, p.1, features),
                    None => (c.ml_prob, c.ml_conf, c.features.clone()),
                }
            } else {
                let features =
                    MarketFeatures::from_market_and_history(&c.market, c.current_price, &c.history);
                match self.predict(&features, c.current_price).await {
                    Some(p) => (p.0, p.1, features),
                    None => (c.ml_prob, c.ml_conf, c.features.clone()),
                }
            };

            let lr = if c.current_price > 0.01 && c.current_price < 0.99 {
                (ml_prob / c.current_price) / ((1.0 - ml_prob) / (1.0 - c.current_price))
            } else {
                1.0
            };

            let reasoning = if news_count > 0 {
                format!(
                    "ML: {:.1}% (market {:.1}%, {} news matched)",
                    ml_prob * 100.0,
                    c.current_price * 100.0,
                    news_count,
                )
            } else {
                format!(
                    "ML: {:.1}% (market {:.1}%)",
                    ml_prob * 100.0,
                    c.current_price * 100.0,
                )
            };

            tracing::info!(
                market = %c.market.question,
                ml_prob = format_args!("{:.1}%", ml_prob * 100.0),
                ml_conf = format_args!("{:.0}%", ml_conf * 100.0),
                price = format_args!("{:.1}%", c.current_price * 100.0),
                news = news_count,
                "Model candidate"
            );

            // Bayesian update: anchor model prediction to market price.
            // Market price is the prior (encodes all public info),
            // model's LR is dampened by confidence × lr_damping before updating.
            // lr_damping < 1.0 reduces model authority (trusts market price more).
            let dampened_lr = bayesian::dampen_lr(lr, ml_conf * self.cfg.lr_damping);
            let prior_odds = bayesian::prob_to_odds(c.current_price);
            let posterior = bayesian::odds_to_prob(prior_odds * dampened_lr);

            let estimate = BayesianEstimate {
                posterior,
                combined_lr: dampened_lr,
                confidence: ml_conf,
                reasoning: reasoning.clone(),
            };
            let (side, edge, bet_price, bet_prob) =
                match bayesian::compute_edge(&estimate, c.current_price) {
                    Some((true, e, p, pr)) => (BetSide::Yes, e, p, pr),
                    Some((false, e, p, pr)) => (BetSide::No, e, p, pr),
                    None => {
                        rejections.push(RejectedSignal {
                            market_id: c.market.market_id.clone(),
                            question: c.market.question.clone(),
                            reason: format!(
                                "no edge (prob {:.0}% ~ price {:.0}%)",
                                ml_prob * 100.0,
                                c.current_price * 100.0
                            ),
                            current_price: Some(c.current_price),
                            estimated_prob: Some(ml_prob),
                            edge: None,
                            confidence: Some(ml_conf),
                            combined_lr: Some(lr),
                        });
                        continue;
                    }
                };

            let reject = |reason: String| RejectedSignal {
                market_id: c.market.market_id.clone(),
                question: c.market.question.clone(),
                reason,
                current_price: Some(c.current_price),
                estimated_prob: Some(ml_prob),
                edge: Some(edge),
                confidence: Some(ml_conf),
                combined_lr: Some(lr),
            };

            // Shared gate: edge, kelly, confidence, YES block (ADR 009), min entry price.
            let gate_input = GateInput {
                side,
                edge,
                bet_price,
                bet_prob,
                confidence: ml_conf,
            };
            let (kelly_size, effective_edge) = match gate(&gate_input, &self.cfg.model_gate()) {
                Ok(g) => (g.kelly_size, g.effective_edge),
                Err(r) => {
                    rejections.push(reject(r.reason));
                    continue;
                }
            };

            tracing::info!(
                market = %c.market.question,
                side = %side,
                eff_edge = format_args!("+{:.1}%", effective_edge * 100.0),
                kelly = format_args!("{:.1}%", kelly_size * 100.0),
                conf = format_args!("{:.0}%", ml_conf * 100.0),
                news = news_count,
                "SIGNAL — passed model filters"
            );

            let news_headlines: Vec<String> =
                matched_news.iter().map(|n| n.title.clone()).collect();
            signals.push(Signal {
                market_id: c.market.market_id.clone(),
                question: c.market.question.clone(),
                side,
                current_price: bet_price,
                estimated_prob: bet_prob,
                confidence: ml_conf,
                edge,
                kelly_size,
                reasoning,
                end_date: c.market.end_date.clone(),
                volume: c.market.volume_num,
                polymarket_url: c.market.polymarket_url(),
                prior: c.current_price,
                combined_lr: lr,
                news_matched_count: news_count,
                source: SignalSource::XgBoost,
                days_to_expiry: parse_days_to_expiry(&c.market.end_date),
                event_slug: c.market.event_slug().map(String::from),
                context: BetContext {
                    btc_price: 0.0,
                    eth_price: 0.0,
                    sol_price: 0.0,
                    btc_24h_change: 0.0,
                    btc_funding_rate: 0.0,
                    btc_open_interest: 0.0,
                    fear_greed: String::new(),
                    book_depth: c.book_stats.depth,
                    news_headlines,
                    signal: None,
                },
                features: Some(signal_features),
            });
        }

        signals.sort_by(|a, b| b.score().partial_cmp(&a.score()).unwrap());

        tracing::info!(
            signals = signals.len(),
            rejections = rejections.len(),
            "Final model-first signals"
        );
        Ok(ScanResult {
            signals,
            rejections,
            markets_scanned,
            news_total,
            news_new,
            news_matched,
            llm_assessed: candidates.len(),
            source_counts,
        })
    }
}
