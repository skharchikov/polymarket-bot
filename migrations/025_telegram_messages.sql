CREATE TABLE IF NOT EXISTS telegram_messages (
    bot        TEXT NOT NULL,
    chat_id    TEXT NOT NULL,
    message_id BIGINT NOT NULL,
    kind       TEXT NOT NULL,
    ref_id     INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (bot, chat_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_telegram_messages_ref ON telegram_messages (bot, kind, ref_id);
