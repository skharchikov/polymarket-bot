use super::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::Mutex;

#[tokio::test(start_paused = true)]
async fn tick_swallows_errors_then_sleeps() {
    let start = tokio::time::Instant::now();
    tick("failing", Duration::from_secs(60), async {
        anyhow::bail!("boom")
    })
    .await;
    assert_eq!(start.elapsed(), Duration::from_secs(60));
}

#[tokio::test(start_paused = true)]
async fn tick_loop_carries_borrowed_state() {
    let mut seen = Vec::new();
    for _ in 0..3 {
        tick("stateful", Duration::from_secs(1), async {
            seen.push(seen.len());
            Ok(())
        })
        .await;
    }
    assert_eq!(seen, vec![0, 1, 2]);
}

#[tokio::test]
async fn prune_worker_coalesces_queued_batches() {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tx.send(vec!["a".to_string(), "b".to_string()]).unwrap();
    tx.send(vec!["b".to_string(), "c".to_string()]).unwrap();
    tx.send(vec!["a".to_string()]).unwrap();
    drop(tx);

    let calls: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let c = Arc::clone(&calls);
    prune_worker(rx, |batch: Vec<String>| {
        let c = Arc::clone(&c);
        async move {
            c.lock().await.push(batch);
            Ok(())
        }
    })
    .await;

    let calls = calls.lock().await;
    assert_eq!(calls.len(), 1, "queued batches collapse into one write");
    let mut ids = calls[0].clone();
    ids.sort();
    assert_eq!(ids, vec!["a", "b", "c"]);
}

#[tokio::test]
async fn prune_worker_survives_deactivate_errors() {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&calls);
    let worker = tokio::spawn(async move {
        prune_worker(rx, |_batch: Vec<String>| {
            c.fetch_add(1, Ordering::SeqCst);
            async { anyhow::bail!("db down") }
        })
        .await
    });
    tx.send(vec!["a".to_string()]).unwrap();
    tokio::task::yield_now().await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    tx.send(vec!["b".to_string()]).unwrap();
    drop(tx);
    worker.await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn incoming_command_from_poll_tuple() {
    let c = IncomingCommand::from((
        "1".to_string(),
        "stats".to_string(),
        Some("u".to_string()),
        None,
        "/stats now".to_string(),
    ));
    assert_eq!(c.chat_id, "1");
    assert_eq!(c.cmd, "stats");
    assert_eq!(c.username.as_deref(), Some("u"));
    assert_eq!(c.first_name, None);
    assert_eq!(c.full_text, "/stats now");
}

#[test]
fn new_user_message_names_user() {
    let c = IncomingCommand {
        chat_id: "42".to_string(),
        cmd: "start".to_string(),
        username: None,
        first_name: Some("Ann".to_string()),
        full_text: "/start".to_string(),
    };
    assert_eq!(
        new_user_message(&c),
        "🆕 *New user joined*\n\n👤 Ann (@—)\n🆔 `42`"
    );
}
