//! News-first pipeline: match news to markets, multi-agent LLM consensus, gate.

use anyhow::Result;
use chrono::Utc;
use rig::completion::Chat;
use std::time::Duration;

use polymarket_common::signal::SignalSource;

use crate::bayesian::{self, AgentAssessment, BayesianEstimate};
use crate::model::features::{MarketFeatures, OrderBookStats};
use crate::rules::{GateInput, gate};
use polymarket_common::data::models::{GammaMarket, PriceTick};
use polymarket_common::storage::portfolio::{BetContext, BetSide};
use polymarket_common::storage::postgres::RejectedSignal;

use super::news::{NewsItem, NewsMatch};

use super::live::{LiveScanner, parse_days_to_expiry};
use super::llm::{AgentRole, LlmEstimate, parse_llm_response, summarize_history};
use super::signal::{ScanResult, Signal};

impl LiveScanner {
    /// Build the shared prompt for all agents (factual data only, no role framing).
    pub(super) fn build_market_prompt(
        market: &GammaMarket,
        current_price: f64,
        news: &[NewsItem],
        history_summary: &str,
        past_bets: &str,
        calibration_summary: &str,
    ) -> String {
        let expiry = market.end_date.as_deref().unwrap_or("Unknown");
        let now = Utc::now();

        let mut news_block = String::new();
        for (i, item) in news.iter().enumerate() {
            let age = item
                .published
                .map(|p| {
                    let mins = (now - p).num_minutes();
                    if mins < 60 {
                        format!("{mins}min ago")
                    } else {
                        format!("{}h ago", mins / 60)
                    }
                })
                .unwrap_or_else(|| "recent".to_string());
            news_block.push_str(&format!(
                "{}. [{}] ({}) {}\n",
                i + 1,
                item.source,
                age,
                item.title
            ));
            if !item.summary.is_empty() {
                news_block.push_str(&format!("   {}\n", item.summary));
            }
        }

        let mut prompt = format!(
            "PREDICTION MARKET:\n\
             Question: \"{question}\"\n\
             Current YES price: {current_price:.4} ({pct:.1}%)\n\
             Expiry: {expiry}\n\
             Now: {now}\n\n\
             PRICE HISTORY:\n{history_summary}\n\n\
             RECENT NEWS:\n{news_block}\n\
             Analyze: Does any of this news change the likelihood of YES?\n\
             Think about it as: in worlds where this event resolves YES, how likely \
             would you be to see this news? Compare to worlds where it resolves NO.\n\
             The current price reflects the market consensus — is there evidence to update it?",
            question = market.question,
            pct = current_price * 100.0,
        );

        if !past_bets.is_empty() {
            prompt.push_str(&format!(
                "\n\nPAST BET ANALYSIS (learn from our mistakes):\n{past_bets}"
            ));
        }

        if !calibration_summary.is_empty() {
            prompt.push_str(&format!("\n\n{calibration_summary}"));
        }

        prompt
    }

    /// Multi-agent Bayesian news impact assessment.
    ///
    /// Each agent estimates a likelihood ratio (how much more likely is this news
    /// in YES-worlds vs NO-worlds). We start from the market price as prior and
    /// apply Bayes' rule sequentially.
    pub(super) async fn assess_news_impact(
        &self,
        market: &GammaMarket,
        current_price: f64,
        news: &[NewsItem],
        history_summary: &str,
        past_bets: &str,
    ) -> Result<(f64, f64, f64, String)> {
        let cal_summary = self.calibration.read().await.summary();
        let prompt = Self::build_market_prompt(
            market,
            current_price,
            news,
            history_summary,
            past_bets,
            &cal_summary,
        );

        let roles = AgentRole::roles_for(self.cfg.consensus_agents);
        let mut assessments: Vec<AgentAssessment> = Vec::new();

        for (i, &role) in roles.iter().enumerate() {
            if i > 0 {
                // 3 RPM = 1 call per 20s, add 1s safety margin
                tracing::info!("Waiting 21s for rate limit...");
                tokio::time::sleep(Duration::from_secs(21)).await;
            }

            let agent = self.build_agent(role);
            let result = agent
                .chat(prompt.as_str(), Vec::<rig::completion::Message>::new())
                .await
                .map_err(|e| anyhow::anyhow!("LLM call ({}) failed: {e}", role.label()))
                .and_then(|resp| parse_llm_response(&resp));

            match result {
                Ok(estimate) => {
                    let (lr, conf, reasoning) = match estimate {
                        LlmEstimate::LikelihoodRatio {
                            lr,
                            confidence,
                            reasoning,
                        } => (lr, confidence, reasoning),
                        LlmEstimate::RawProbability {
                            probability,
                            confidence,
                            reasoning,
                        } => {
                            // Fallback: convert raw probability to LR relative to market price
                            let lr = bayesian::prob_to_odds(probability)
                                / bayesian::prob_to_odds(current_price);
                            tracing::debug!(
                                agent = role.label(),
                                "Legacy probability response, converted to LR={lr:.2}"
                            );
                            (lr.clamp(0.1, 10.0), confidence, reasoning)
                        }
                    };

                    tracing::info!(
                        market = %market.question,
                        agent = role.label(),
                        lr = format_args!("{lr:.2}"),
                        conf = format_args!("{:.0}%", conf * 100.0),
                        "{reasoning}",
                    );

                    self.log_estimate(market, role.label(), lr, conf, None, None, current_price)
                        .await;

                    assessments.push(AgentAssessment {
                        role: role.label().to_string(),
                        likelihood_ratio: lr,
                        confidence: conf,
                        reasoning,
                    });
                }
                Err(e) => {
                    tracing::warn!(
                        market = %market.question,
                        agent = role.label(),
                        err = format!("{e:#}"),
                        "Agent assessment failed, continuing with remaining agents"
                    );
                }
            }
        }

        if assessments.is_empty() {
            anyhow::bail!("All agents failed for market: {}", market.question);
        }

        // Bayesian update: market price as prior, agents provide evidence
        let estimate = bayesian::bayesian_update(current_price, &assessments);

        // Apply calibration correction to the posterior
        let calibrated_prob = self.calibration.read().await.correct(estimate.posterior);

        if (calibrated_prob - estimate.posterior).abs() > 0.02 {
            tracing::info!(
                raw = format_args!("{:.1}%", estimate.posterior * 100.0),
                calibrated = format_args!("{:.1}%", calibrated_prob * 100.0),
                "Calibration correction applied"
            );
        }

        // Log consensus estimate
        self.log_estimate(
            market,
            "bayesian",
            estimate.posterior,
            estimate.confidence,
            Some(calibrated_prob),
            Some(estimate.confidence),
            current_price,
        )
        .await;

        tracing::info!(
            market = %market.question,
            prior = format_args!("{:.1}%", current_price * 100.0),
            posterior = format_args!("{:.1}%", calibrated_prob * 100.0),
            lr = format_args!("{:.2}", estimate.combined_lr),
            conf = format_args!("{:.0}%", estimate.confidence * 100.0),
            "Bayesian assessment"
        );

        Ok((
            calibrated_prob,
            estimate.confidence,
            estimate.combined_lr,
            estimate.reasoning,
        ))
    }

    /// NEWS-FIRST funnel (fallback when no XGBoost model): news → match → LLM → bet.
    pub(super) async fn scan_news_first(
        &self,
        eligible: &[GammaMarket],
        past_bets_summary: &str,
        seen_headlines: &mut std::collections::HashSet<String>,
        markets_scanned: usize,
    ) -> Result<ScanResult> {
        // Fetch news
        let (mut news, source_counts) = self.news.fetch_all().await;
        let news_total = news.len();

        let freshness_cutoff = chrono::Utc::now() - chrono::Duration::hours(4);
        news.retain(|item| {
            item.published
                .map(|p| p >= freshness_cutoff)
                .unwrap_or(true)
        });

        // Dedup seen headlines
        news.retain(|item| {
            let key = item
                .title
                .to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric())
                .take(60)
                .collect::<String>();
            !seen_headlines.contains(&key)
        });
        for item in &news {
            let key = item
                .title
                .to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric())
                .take(60)
                .collect::<String>();
            seen_headlines.insert(key);
        }
        if seen_headlines.len() > 3000 {
            let drain_count = seen_headlines.len() - 2000;
            let keys: Vec<String> = seen_headlines.iter().take(drain_count).cloned().collect();
            for k in keys {
                seen_headlines.remove(&k);
            }
        }
        let news_new = news.len();

        if news.is_empty() {
            tracing::warn!("No news fetched — check network/API access");
            return Ok(ScanResult {
                signals: Vec::new(),
                rejections: Vec::new(),
                markets_scanned,
                news_total,
                news_new: 0,
                news_matched: 0,
                llm_assessed: 0,
                source_counts,
            });
        }

        // Match news to markets
        let matches = self.news.match_to_markets(&news, eligible).await?;
        let news_matched = matches.len();

        if matches.is_empty() {
            return Ok(ScanResult {
                signals: Vec::new(),
                rejections: Vec::new(),
                markets_scanned,
                news_total,
                news_new,
                news_matched: 0,
                llm_assessed: 0,
                source_counts,
            });
        }

        // Fetch depth + history for top matches
        let mut candidates: Vec<(NewsMatch, f64, String, Vec<PriceTick>, OrderBookStats)> =
            Vec::new();
        for nm in matches.iter().take(self.cfg.max_llm_candidates * 2) {
            let token_id = nm.market.yes_token_id().unwrap();
            let current_price = nm.market.yes_price().unwrap_or(0.0);

            tokio::time::sleep(Duration::from_millis(100)).await;
            let book_stats = self
                .fetch_order_book_stats(&token_id)
                .await
                .unwrap_or_default();
            if book_stats.depth < self.cfg.min_book_depth {
                continue;
            }

            tokio::time::sleep(Duration::from_millis(100)).await;
            let history = self
                .fetch_price_history(&token_id)
                .await
                .unwrap_or_default();
            let history_summary = summarize_history(&history, current_price);

            candidates.push((
                nm.clone(),
                current_price,
                history_summary,
                history,
                book_stats,
            ));
            if candidates.len() >= self.cfg.max_llm_candidates {
                break;
            }
        }

        if candidates.is_empty() {
            return Ok(ScanResult {
                signals: Vec::new(),
                rejections: Vec::new(),
                markets_scanned,
                news_total,
                news_new,
                news_matched,
                llm_assessed: 0,
                source_counts,
            });
        }

        tracing::info!(count = candidates.len(), "Assessing candidates (LLM only)");

        // LLM assessment for each candidate
        let mut signals = Vec::new();
        let mut rejections = Vec::new();

        for (i, (nm, current_price, history_summary, history, book_stats)) in
            candidates.iter().enumerate()
        {
            if i > 0 {
                tracing::info!("Waiting 21s for rate limit...");
                tokio::time::sleep(Duration::from_secs(21)).await;
            }

            let (prob, confidence, combined_lr, reasoning) = match self
                .assess_news_impact(
                    &nm.market,
                    *current_price,
                    &nm.news,
                    history_summary,
                    past_bets_summary,
                )
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!(market = %nm.market.market_id, err = format!("{e:#}"), "LLM failed");
                    continue;
                }
            };

            let estimate = BayesianEstimate {
                posterior: prob,
                combined_lr: 0.0,
                confidence,
                reasoning: reasoning.clone(),
            };
            let (side, edge, bet_price, bet_prob) =
                match bayesian::compute_edge(&estimate, *current_price) {
                    Some((true, e, p, pr)) => (BetSide::Yes, e, p, pr),
                    Some((false, e, p, pr)) => (BetSide::No, e, p, pr),
                    None => {
                        rejections.push(RejectedSignal {
                            market_id: nm.market.market_id.clone(),
                            question: nm.market.question.clone(),
                            reason: format!(
                                "no edge (prob {:.0}% ~ price {:.0}%)",
                                prob * 100.0,
                                current_price * 100.0
                            ),
                            current_price: Some(*current_price),
                            estimated_prob: Some(prob),
                            edge: None,
                            confidence: Some(confidence),
                            combined_lr: Some(combined_lr),
                        });
                        continue;
                    }
                };

            let gate_input = GateInput {
                side,
                edge,
                bet_price,
                bet_prob,
                confidence,
            };
            let kelly_size = match gate(&gate_input, &self.cfg.news_gate()) {
                Ok(g) => g.kelly_size,
                Err(r) => {
                    rejections.push(RejectedSignal {
                        market_id: nm.market.market_id.clone(),
                        question: nm.market.question.clone(),
                        reason: r.reason,
                        current_price: Some(*current_price),
                        estimated_prob: Some(prob),
                        edge: Some(edge),
                        confidence: Some(confidence),
                        combined_lr: Some(combined_lr),
                    });
                    continue;
                }
            };

            let news_headlines: Vec<String> = nm.news.iter().map(|n| n.title.clone()).collect();
            let signal_features =
                MarketFeatures::from_market_and_history(&nm.market, *current_price, history);
            signals.push(Signal {
                market_id: nm.market.market_id.clone(),
                question: nm.market.question.clone(),
                side,
                current_price: bet_price,
                estimated_prob: bet_prob,
                confidence,
                edge,
                kelly_size,
                reasoning,
                end_date: nm.market.end_date.clone(),
                volume: nm.market.volume_num,
                polymarket_url: nm.market.polymarket_url(),
                prior: *current_price,
                combined_lr,
                news_matched_count: nm.news.len(),
                source: SignalSource::LlmConsensus,
                days_to_expiry: parse_days_to_expiry(&nm.market.end_date),
                event_slug: nm.market.event_slug().map(String::from),
                context: BetContext {
                    btc_price: 0.0,
                    eth_price: 0.0,
                    sol_price: 0.0,
                    btc_24h_change: 0.0,
                    btc_funding_rate: 0.0,
                    btc_open_interest: 0.0,
                    fear_greed: String::new(),
                    book_depth: book_stats.depth,
                    news_headlines,
                    signal: None,
                },
                features: Some(signal_features),
            });
        }

        signals.sort_by(|a, b| b.score().partial_cmp(&a.score()).unwrap());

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
