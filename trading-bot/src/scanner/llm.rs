//! LLM agent roles, prompt helpers and response parsing.

use anyhow::{Context, Result};

use polymarket_common::data::models::PriceTick;

/// Agent roles for multi-agent consensus.
#[derive(Debug, Clone, Copy)]
pub enum AgentRole {
    /// Conservative: assumes market is efficient, looks for reasons news is priced in.
    Skeptic,
    /// Aggressive: looks for catalysts the market hasn't absorbed yet.
    Catalyst,
    /// Statistical: ignores narratives, focuses on base rates and historical patterns.
    BaseRate,
}

impl AgentRole {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Skeptic => "skeptic",
            Self::Catalyst => "catalyst",
            Self::BaseRate => "base_rate",
        }
    }

    pub(super) fn temperature(self) -> f64 {
        match self {
            Self::Skeptic => 0.1,
            Self::Catalyst => 0.3,
            Self::BaseRate => 0.2,
        }
    }

    pub(super) fn preamble(self) -> &'static str {
        match self {
            Self::Skeptic => {
                "You are a SKEPTICAL prediction market analyst using Bayesian reasoning.\n\n\
                 Your default assumption: the market price is already correct. News is usually \
                 already priced in. Your job is to find reasons why the current price is RIGHT \
                 and push back against overreaction to headlines.\n\n\
                 Only give high confidence (>0.7) when you find genuinely new, market-moving \
                 information that clearly hasn't been absorbed.\n\n\
                 Respond with ONLY a JSON object:\n\
                 {\"likelihood_ratio\": X.XX, \"confidence\": 0.XX, \"reasoning\": \"one sentence\"}\n\n\
                 - likelihood_ratio: how much more likely is this news in a world where YES happens \
                   vs a world where NO happens. Examples:\n\
                   * 1.0 = news is equally likely either way (uninformative)\n\
                   * 2.0 = news is 2x more likely if YES happens (moderate YES evidence)\n\
                   * 0.5 = news is 2x more likely if NO happens (moderate NO evidence)\n\
                   * Range: 0.1 to 10.0\n\
                 - confidence: 0.0 (no useful info) to 1.0 (highly certain about your LR estimate)\n\
                 - reasoning: explain why the market IS or ISN'T already priced correctly"
            }
            Self::Catalyst => {
                "You are an AGGRESSIVE prediction market analyst using Bayesian reasoning.\n\n\
                 Your job: find fresh information that the market hasn't absorbed yet. \
                 Look for breaking news, policy changes, data releases, and events that \
                 clearly shift probabilities.\n\n\
                 Think in terms of evidence strength:\n\
                 - Would you expect to see this news MORE in worlds where YES happens, or NO?\n\
                 - How much more? That ratio is your likelihood ratio.\n\n\
                 Be calibrated, but don't be afraid to express conviction when evidence is strong.\n\n\
                 Respond with ONLY a JSON object:\n\
                 {\"likelihood_ratio\": X.XX, \"confidence\": 0.XX, \"reasoning\": \"one sentence\"}\n\n\
                 - likelihood_ratio: P(news | YES) / P(news | NO). Examples:\n\
                   * 1.0 = uninformative\n\
                   * 3.0 = strong YES evidence (news 3x more likely in YES-worlds)\n\
                   * 0.3 = strong NO evidence (news 3x more likely in NO-worlds)\n\
                   * Range: 0.1 to 10.0\n\
                 - confidence: 0.0 (no useful info) to 1.0 (highly certain about your LR estimate)\n\
                 - reasoning: explain what catalyst matters and why"
            }
            Self::BaseRate => {
                "You are a STATISTICAL prediction market analyst using Bayesian reasoning.\n\n\
                 Ignore narratives and hype. Focus on:\n\
                 1. Historical base rates: how often do events like this happen?\n\
                 2. Price history momentum: is the trend meaningful or noise?\n\
                 3. Time to expiry: how much can the probability realistically move?\n\n\
                 Estimate the likelihood ratio from a purely statistical perspective.\n\n\
                 Respond with ONLY a JSON object:\n\
                 {\"likelihood_ratio\": X.XX, \"confidence\": 0.XX, \"reasoning\": \"one sentence\"}\n\n\
                 - likelihood_ratio: P(news | YES) / P(news | NO) based on base rates. Examples:\n\
                   * 1.0 = news doesn't statistically change anything\n\
                   * 1.5 = mild statistical evidence for YES\n\
                   * 0.7 = mild statistical evidence for NO\n\
                   * Range: 0.1 to 10.0\n\
                 - confidence: 0.0 (no useful info) to 1.0 (highly certain about your LR estimate)\n\
                 - reasoning: explain the base rate and any statistical adjustment"
            }
        }
    }

    /// Return the first N roles to use for consensus.
    pub(super) fn roles_for(n: usize) -> Vec<Self> {
        let all = [Self::Skeptic, Self::Catalyst, Self::BaseRate];
        all.into_iter().take(n.clamp(1, 3)).collect()
    }
}

pub(super) fn summarize_history(history: &[PriceTick], current_price: f64) -> String {
    if history.len() < 3 {
        return format!(
            "Current price: {:.1}%, minimal history",
            current_price * 100.0
        );
    }

    let prices: Vec<f64> = history.iter().map(|t| t.p).collect();
    let recent: Vec<String> = prices
        .iter()
        .rev()
        .take(10)
        .rev()
        .map(|p| format!("{:.2}", p))
        .collect();
    let min = prices.iter().cloned().fold(f64::MAX, f64::min);
    let max = prices.iter().cloned().fold(f64::MIN, f64::max);
    let avg = prices.iter().sum::<f64>() / prices.len() as f64;

    // Recent movement (last 5 ticks vs 5 before that)
    let n = prices.len();
    let recent_avg = if n >= 5 {
        prices[n - 5..].iter().sum::<f64>() / 5.0
    } else {
        avg
    };
    let older_avg = if n >= 10 {
        prices[n - 10..n - 5].iter().sum::<f64>() / 5.0
    } else {
        avg
    };
    let momentum = recent_avg - older_avg;

    format!(
        "Recent prices: [{}]\nRange: {min:.2}-{max:.2}, avg={avg:.2}\nMomentum: {:+.3} (recent vs prior)\nTicks: {n}",
        recent.join(", "),
        momentum,
    )
}

/// Parsed LLM response — either a likelihood ratio (new) or raw probability (legacy).
pub(super) enum LlmEstimate {
    LikelihoodRatio {
        lr: f64,
        confidence: f64,
        reasoning: String,
    },
    RawProbability {
        probability: f64,
        confidence: f64,
        reasoning: String,
    },
}

pub(super) fn parse_llm_response(response: &str) -> Result<LlmEstimate> {
    let json_str = if let Some(start) = response.find('{') {
        if let Some(end) = response[start..].find('}') {
            &response[start..=start + end]
        } else {
            response
        }
    } else {
        response
    };

    #[derive(serde::Deserialize)]
    struct Est {
        #[serde(default)]
        likelihood_ratio: Option<f64>,
        #[serde(default)]
        probability: Option<f64>,
        #[serde(default = "default_confidence")]
        confidence: f64,
        #[serde(default)]
        reasoning: String,
    }
    fn default_confidence() -> f64 {
        0.5
    }

    let est: Est = serde_json::from_str(json_str).context("failed to parse LLM response")?;

    if let Some(lr) = est.likelihood_ratio {
        Ok(LlmEstimate::LikelihoodRatio {
            lr: lr.clamp(0.1, 10.0),
            confidence: est.confidence.clamp(0.0, 1.0),
            reasoning: est.reasoning,
        })
    } else if let Some(prob) = est.probability {
        Ok(LlmEstimate::RawProbability {
            probability: prob.clamp(0.01, 0.99),
            confidence: est.confidence.clamp(0.0, 1.0),
            reasoning: est.reasoning,
        })
    } else {
        anyhow::bail!("LLM response missing both likelihood_ratio and probability")
    }
}

/// Strip characters that break Telegram MarkdownV1 inside italic `_..._` blocks.
pub(super) fn sanitize_markdown(s: &str) -> String {
    s.replace(['_', '*'], " ")
        .replace('`', "'")
        .replace('[', "(")
        .replace(']', ")")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roles_for_clamped() {
        assert_eq!(AgentRole::roles_for(0).len(), 1);
        assert_eq!(AgentRole::roles_for(1).len(), 1);
        assert_eq!(AgentRole::roles_for(2).len(), 2);
        assert_eq!(AgentRole::roles_for(3).len(), 3);
        assert_eq!(AgentRole::roles_for(99).len(), 3);
    }

    #[test]
    fn test_roles_for_order() {
        let roles = AgentRole::roles_for(3);
        assert_eq!(roles[0].label(), "skeptic");
        assert_eq!(roles[1].label(), "catalyst");
        assert_eq!(roles[2].label(), "base_rate");
    }

    #[test]
    fn test_parse_lr_json() {
        let input = r#"{"likelihood_ratio": 2.5, "confidence": 0.8, "reasoning": "strong signal"}"#;
        match parse_llm_response(input).unwrap() {
            LlmEstimate::LikelihoodRatio {
                lr,
                confidence,
                reasoning,
            } => {
                assert!((lr - 2.5).abs() < 1e-9);
                assert!((confidence - 0.8).abs() < 1e-9);
                assert_eq!(reasoning, "strong signal");
            }
            _ => panic!("expected LikelihoodRatio"),
        }
    }

    #[test]
    fn test_parse_lr_clamped() {
        let input = r#"{"likelihood_ratio": 50.0, "confidence": 0.9, "reasoning": "extreme"}"#;
        match parse_llm_response(input).unwrap() {
            LlmEstimate::LikelihoodRatio { lr, .. } => {
                assert!((lr - 10.0).abs() < 1e-9, "LR should clamp to 10.0");
            }
            _ => panic!("expected LikelihoodRatio"),
        }
    }

    #[test]
    fn test_parse_legacy_probability() {
        let input = r#"{"probability": 0.75, "confidence": 0.8, "reasoning": "strong signal"}"#;
        match parse_llm_response(input).unwrap() {
            LlmEstimate::RawProbability {
                probability,
                confidence,
                ..
            } => {
                assert!((probability - 0.75).abs() < 1e-9);
                assert!((confidence - 0.8).abs() < 1e-9);
            }
            _ => panic!("expected RawProbability"),
        }
    }

    #[test]
    fn test_parse_lr_preferred_over_probability() {
        // If both are present, LR takes precedence
        let input = r#"{"likelihood_ratio": 1.5, "probability": 0.75, "confidence": 0.8, "reasoning": "both"}"#;
        match parse_llm_response(input).unwrap() {
            LlmEstimate::LikelihoodRatio { lr, .. } => {
                assert!((lr - 1.5).abs() < 1e-9);
            }
            _ => panic!("expected LikelihoodRatio when both present"),
        }
    }

    #[test]
    fn test_parse_json_with_surrounding_text() {
        let input = "Here is my analysis:\n{\"likelihood_ratio\": 1.8, \"confidence\": 0.4, \"reasoning\": \"weak\"}\nThat's all.";
        match parse_llm_response(input).unwrap() {
            LlmEstimate::LikelihoodRatio { lr, confidence, .. } => {
                assert!((lr - 1.8).abs() < 1e-9);
                assert!((confidence - 0.4).abs() < 1e-9);
            }
            _ => panic!("expected LikelihoodRatio"),
        }
    }

    #[test]
    fn test_parse_clamps_extreme_values() {
        let input = r#"{"likelihood_ratio": 0.01, "confidence": -0.5, "reasoning": "extreme"}"#;
        match parse_llm_response(input).unwrap() {
            LlmEstimate::LikelihoodRatio { lr, confidence, .. } => {
                assert!((lr - 0.1).abs() < 1e-9, "LR should clamp to 0.1");
                assert!(confidence < 1e-9, "confidence should clamp to 0");
            }
            _ => panic!("expected LikelihoodRatio"),
        }
    }

    #[test]
    fn test_parse_missing_confidence_defaults() {
        let input = r#"{"likelihood_ratio": 1.2}"#;
        match parse_llm_response(input).unwrap() {
            LlmEstimate::LikelihoodRatio { confidence, .. } => {
                assert!((confidence - 0.5).abs() < 1e-9); // default_confidence
            }
            _ => panic!("expected LikelihoodRatio"),
        }
    }

    #[test]
    fn test_parse_missing_both_fails() {
        let input = r#"{"confidence": 0.8, "reasoning": "no estimate"}"#;
        assert!(parse_llm_response(input).is_err());
    }

    #[test]
    fn test_parse_invalid_json_fails() {
        assert!(parse_llm_response("not json at all").is_err());
    }

    #[test]
    fn test_sanitize_strips_markdown_chars() {
        let input = "BTC_price *surged* to `$100k` [link]";
        let result = sanitize_markdown(input);
        assert!(!result.contains('_'));
        assert!(!result.contains('*'));
        assert!(!result.contains('`'));
        assert!(!result.contains('['));
        assert!(!result.contains(']'));
    }

    #[test]
    fn test_sanitize_preserves_normal_text() {
        let input = "Bitcoin rose 5% today";
        assert_eq!(sanitize_markdown(input), input);
    }

    #[test]
    fn test_summarize_history_minimal() {
        let result = summarize_history(&[], 0.5);
        assert!(result.contains("minimal history"));
    }

    #[test]
    fn test_summarize_history_with_data() {
        let ticks: Vec<polymarket_common::data::models::PriceTick> = (0..20)
            .map(|i| polymarket_common::data::models::PriceTick {
                t: 1000 + i,
                p: 0.4 + (i as f64) * 0.01,
            })
            .collect();
        let result = summarize_history(&ticks, 0.59);
        assert!(result.contains("Recent prices:"));
        assert!(result.contains("Momentum:"));
        assert!(result.contains("Ticks: 20"));
    }

    #[test]
    fn test_parse_nested_json() {
        // LLM sometimes wraps in markdown code blocks
        let input = "```json\n{\"likelihood_ratio\": 1.5, \"confidence\": 0.6, \"reasoning\": \"test\"}\n```";
        match parse_llm_response(input).unwrap() {
            LlmEstimate::LikelihoodRatio { lr, .. } => {
                assert!((lr - 1.5).abs() < 1e-9);
            }
            _ => panic!("expected LikelihoodRatio"),
        }
    }

    #[test]
    fn test_parse_legacy_probability_boundaries() {
        // probability of exactly 0.0 should clamp to 0.01
        let input = r#"{"probability": 0.0, "confidence": 0.5, "reasoning": "no chance"}"#;
        match parse_llm_response(input).unwrap() {
            LlmEstimate::RawProbability { probability, .. } => {
                assert!((probability - 0.01).abs() < 1e-9);
            }
            _ => panic!("expected RawProbability"),
        }
    }
}
