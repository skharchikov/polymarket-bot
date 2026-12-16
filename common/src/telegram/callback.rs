const PREFIX: &str = "v1:";

/// Encode callback data as `v1:` + parts joined by `:` (Telegram limit: 64 bytes).
pub fn encode(parts: &[&str]) -> String {
    let data = format!("{PREFIX}{}", parts.join(":"));
    debug_assert!(data.len() <= 64, "callback data too long: {data}");
    data
}

/// Decode callback data; `None` unless it carries the `v1:` prefix.
pub fn decode(data: &str) -> Option<Vec<&str>> {
    data.strip_prefix(PREFIX)
        .map(|rest| rest.split(':').collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_fits_64_bytes() {
        let addr = format!("0x{}", "ab".repeat(20));
        let data = encode(&["tr", &addr, "lm"]);
        assert!(data.len() <= 64, "{}", data.len());
        assert_eq!(decode(&data), Some(vec!["tr", addr.as_str(), "lm"]));
    }

    #[test]
    fn rejects_unknown_prefix() {
        assert_eq!(decode("home"), None);
        assert_eq!(decode("v2:home"), None);
    }
}
