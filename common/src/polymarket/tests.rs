use super::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Minimal HTTP fixture server: answers each request whose path+query
/// starts with a registered prefix (longest prefix wins) with its body,
/// everything else with 404. Records every requested path.
struct Fixture {
    base: String,
    seen: Arc<Mutex<Vec<String>>>,
}

async fn serve(routes: &[(&str, &str)]) -> Fixture {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let routes: Arc<HashMap<String, String>> = Arc::new(
        routes
            .iter()
            .map(|(p, b)| (p.to_string(), b.to_string()))
            .collect(),
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_srv = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let routes = Arc::clone(&routes);
            let seen = Arc::clone(&seen_srv);
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 1024];
                while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = sock.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let req = String::from_utf8_lossy(&buf);
                let path = req.split_whitespace().nth(1).unwrap_or("/").to_string();
                seen.lock().unwrap().push(path.clone());
                let hit = routes
                    .iter()
                    .filter(|(p, _)| path.starts_with(p.as_str()))
                    .max_by_key(|(p, _)| p.len());
                let (status, body) = match hit {
                    Some((_, b)) => ("200 OK", b.clone()),
                    None => ("404 Not Found", "not found".to_string()),
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });
    Fixture { base, seen }
}

fn client(f: &Fixture) -> PolymarketClient {
    PolymarketClient::with_base_urls(
        reqwest::Client::new(),
        &format!("{}/gamma", f.base),
        &format!("{}/clob", f.base),
    )
}

fn market_json(id: &str, prices: &str) -> String {
    format!(
        r#"{{"id":"{id}","question":"Q{id}?","outcomePrices":"{prices}","outcomes":"[\"Yes\",\"No\"]","slug":"m-{id}","events":[{{"slug":"ev-{id}"}}]}}"#
    )
}

#[tokio::test]
async fn market_parses_gamma_market_by_id() {
    let body = market_json("42", r#"[\"0.3\",\"0.7\"]"#);
    let f = serve(&[("/gamma/markets/42", &body)]).await;
    let m = client(&f).market("42").await.unwrap();
    assert_eq!(m.market_id, "42");
    assert_eq!(m.yes_price(), Some(0.3));
}

#[tokio::test]
async fn resolution_reports_yes_win() {
    let body = market_json("7", r#"[\"1\",\"0\"]"#);
    let f = serve(&[("/gamma/markets/7", &body)]).await;
    assert_eq!(client(&f).resolution("7").await.unwrap(), Some(true));
}

#[tokio::test]
async fn resolution_is_none_while_open() {
    let body = market_json("7", r#"[\"0.4\",\"0.6\"]"#);
    let f = serve(&[("/gamma/markets/7", &body)]).await;
    assert_eq!(client(&f).resolution("7").await.unwrap(), None);
}

#[tokio::test]
async fn market_errors_on_unparseable_body() {
    let f = serve(&[("/gamma/markets/9", "{\"nope\":1}")]).await;
    assert!(client(&f).market("9").await.is_err());
}

#[tokio::test]
async fn yes_prices_stay_aligned_and_failures_are_none() {
    let a = market_json("1", r#"[\"0.2\",\"0.8\"]"#);
    let c = market_json("3", r#"[\"0.9\",\"0.1\"]"#);
    let f = serve(&[("/gamma/markets/1", &a), ("/gamma/markets/3", &c)]).await;
    let got = client(&f).yes_prices(&["1", "2", "3"]).await;
    assert_eq!(got, vec![Some(0.2), None, Some(0.9)]);
}

#[tokio::test]
async fn market_with_events_uses_query_endpoint() {
    let body = format!("[{}]", market_json("5", r#"[\"0.5\",\"0.5\"]"#));
    let f = serve(&[("/gamma/markets?id=5", &body)]).await;
    let m = client(&f).market_with_events("5").await.unwrap();
    assert_eq!(m.event_slug(), Some("ev-5"));
}

#[tokio::test]
async fn market_by_slug_errors_when_empty() {
    let f = serve(&[("/gamma/markets?slug=gone", "[]")]).await;
    assert!(client(&f).market_by_slug("gone").await.is_err());
}

#[tokio::test]
async fn active_markets_pages_until_short_page() {
    let page1: Vec<String> = (0..100)
        .map(|i| market_json(&i.to_string(), r#"[\"0.5\",\"0.5\"]"#))
        .collect();
    let page1 = format!("[{}]", page1.join(","));
    let page2 = format!("[{}]", market_json("100", r#"[\"0.5\",\"0.5\"]"#));
    let f = serve(&[
        (
            "/gamma/markets?closed=false&active=true&limit=100&offset=0&",
            &page1,
        ),
        (
            "/gamma/markets?closed=false&active=true&limit=100&offset=100&",
            &page2,
        ),
    ])
    .await;
    let all = client(&f).active_markets(10_000).await.unwrap();
    assert_eq!(all.len(), 101);
    assert_eq!(f.seen.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn active_markets_stops_at_max() {
    let page1: Vec<String> = (0..100)
        .map(|i| market_json(&i.to_string(), r#"[\"0.5\",\"0.5\"]"#))
        .collect();
    let page1 = format!("[{}]", page1.join(","));
    let f = serve(&[("/gamma/markets?closed=false", &page1)]).await;
    let all = client(&f).active_markets(50).await.unwrap();
    assert_eq!(all.len(), 100);
    assert_eq!(f.seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn active_markets_errors_on_http_error() {
    let f = serve(&[]).await;
    assert!(client(&f).active_markets(100).await.is_err());
}

#[tokio::test]
async fn price_history_passes_fidelity() {
    let f = serve(&[("/clob/prices-history", r#"{"history":[{"t":1,"p":0.5}]}"#)]).await;
    let ticks = client(&f).price_history("tok", Some(60)).await.unwrap();
    assert_eq!(ticks.len(), 1);
    assert_eq!(
        f.seen.lock().unwrap()[0],
        "/clob/prices-history?market=tok&interval=max&fidelity=60"
    );
}

#[tokio::test]
async fn price_history_without_fidelity_omits_param() {
    let f = serve(&[("/clob/prices-history", r#"{"history":[]}"#)]).await;
    client(&f).price_history("tok", None).await.unwrap();
    assert_eq!(
        f.seen.lock().unwrap()[0],
        "/clob/prices-history?market=tok&interval=max"
    );
}

#[tokio::test]
async fn order_book_parses_levels_and_defaults_bad_numbers_to_zero() {
    let f = serve(&[(
        "/clob/book?token_id=tok",
        r#"{"bids":[{"price":"0.4","size":"10"},{"price":"x","size":"5"}],"asks":[{"price":"0.6","size":"2"}]}"#,
    )])
    .await;
    let book = client(&f).order_book("tok").await.unwrap();
    assert_eq!(
        book.bids,
        vec![
            BookLevel {
                price: 0.4,
                size: 10.0
            },
            BookLevel {
                price: 0.0,
                size: 5.0
            }
        ]
    );
    assert_eq!(
        book.asks,
        vec![BookLevel {
            price: 0.6,
            size: 2.0
        }]
    );
}

#[tokio::test]
async fn bet_url_built_from_event_slug() {
    let body = market_json("8", r#"[\"0.5\",\"0.5\"]"#);
    let f = serve(&[("/gamma/markets/8", &body)]).await;
    assert_eq!(
        client(&f).bet_url("8").await.as_deref(),
        Some("https://polymarket.com/event/ev-8/m-8")
    );
}

#[tokio::test]
async fn bet_url_none_without_event() {
    let f = serve(&[(
        "/gamma/markets/8",
        r#"{"id":"8","question":"Q?","slug":"m-8"}"#,
    )])
    .await;
    assert_eq!(client(&f).bet_url("8").await, None);
}
