#!/usr/bin/env python3
"""Tests for proactive outbox + pacing + context-token aging (2026-12-29).

A proactive push failing with the stale-context_token signature
('prepare failed' on both the cached-token attempt and the tokenless
retry) must land in outbox.json instead of being lost, and
cmd_outbox_flush must resend it once the channel works again.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_DIR = tempfile.mkdtemp(prefix="ilink-test-outbox-")
os.environ["ILINK_DATA_DIR"] = DATA_DIR
os.environ["ILINK_OUTBOX_AUTOFLUSH"] = "0"
import ilink  # noqa: E402

PREPARE_FAILED = {"code": 0, "ret": -2, "errmsg": "prepare failed"}
OK = {"code": 0, "ret": 0, "message_id": "m-1"}


def _pin_paths():
    ilink.BRIDGE = DATA_DIR
    for name, fname in [
            ("SESSION_FILE", "session.json"),
            ("CONTACTS_FILE", "contacts.json"),
            ("CONTACTS_LOCK_FILE", "contacts.lock"),
            ("SEND_AUDIT_FILE", "send_audit.jsonl"),
            ("SEND_LEDGER_FILE", "send_ledger.json"),
            ("SEND_LEDGER_LOCK_FILE", "send_ledger.lock"),
            ("OUTBOX_FILE", "outbox.json"),
            ("OUTBOX_LOCK_FILE", "outbox.lock"),
            ("OUTBOX_FLUSH_LOCK_FILE", "outbox-flush.lock"),
            ("PROACTIVE_PACE_FILE", "proactive-pace.json"),
            ("PROACTIVE_PACE_LOCK_FILE", "proactive-pace.lock"),
            ("DELIVERY_PENDING_FILE", "delivery_pending.json"),
            ("DELIVERY_PENDING_LOCK_FILE", "delivery_pending.lock"),
            ("QUOTE_CACHE_FILE", "quote_cache.json"),
            ("QUOTE_CACHE_LOCK_FILE", "quote_cache.lock"),
            ("TOKEN_STALE_FILE", "token_stale.json")]:
        setattr(ilink, name, os.path.join(DATA_DIR, fname))
    ilink.OUTBOX_MEDIA_DIR = os.path.join(DATA_DIR, "outbox-media")
    with open(ilink.SESSION_FILE, "w") as f:
        json.dump({"bot_token": "tok"}, f)
    with open(ilink.CONTACTS_FILE, "w") as f:
        json.dump({"u1": {"context_token": "ctx-1",
                          "updated_at": int(time.time())}}, f)
    for p in (ilink.SEND_AUDIT_FILE, ilink.SEND_LEDGER_FILE,
              ilink.OUTBOX_FILE, ilink.PROACTIVE_PACE_FILE):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def _run(func, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = func(*args, **kwargs)
    return code, buf.getvalue()


class OutboxPacingTest(unittest.TestCase):
    def setUp(self):
        _pin_paths()
        os.environ["ILINK_PROACTIVE_MIN_INTERVAL_SECS"] = "0"

    def tearDown(self):
        os.environ.pop("ILINK_PROACTIVE_MIN_INTERVAL_SECS", None)

    def test_prepare_failed_queues_then_flush_resends(self):
        with mock.patch.object(ilink, "api", return_value=dict(PREPARE_FAILED)), \
                mock.patch.object(ilink.time, "sleep", lambda s: None):
            code, out = _run(ilink.cmd_proactive, "u1", "hello")
        self.assertEqual(code, 1)
        self.assertIn("PROACTIVE_FAILED:context_token_stale", out)
        self.assertIn("PROACTIVE_QUEUED:", out)
        entries = ilink._load_outbox()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["text"], "hello")
        self.assertEqual(entries[0]["attempts"], 1)
        # Channel healthy again: flush delivers and drains the queue.
        with mock.patch.object(ilink, "api", return_value=dict(OK)):
            code, out = _run(ilink.cmd_outbox_flush)
        self.assertEqual(code, 0)
        self.assertIn("OUTBOX_FLUSH_DONE:sent=1 remaining=0", out)
        self.assertEqual(ilink._load_outbox(), [])

    def test_flush_failure_stops_batch_and_counts_attempt(self):
        ilink._save_outbox([
            {"id": "a", "to": "u1", "kind": "text", "text": "one",
             "key": "k-a", "attempts": 1, "enqueued_at": int(time.time())},
            {"id": "b", "to": "u1", "kind": "text", "text": "two",
             "key": "k-b", "attempts": 1, "enqueued_at": int(time.time())},
        ])
        with mock.patch.object(ilink, "api", return_value=dict(PREPARE_FAILED)), \
                mock.patch.object(ilink.time, "sleep", lambda s: None):
            code, out = _run(ilink.cmd_outbox_flush)
        self.assertEqual(code, 1)
        entries = {e["id"]: e for e in ilink._load_outbox()}
        self.assertEqual(entries["a"]["attempts"], 2)
        self.assertEqual(entries["b"]["attempts"], 1)  # batch stopped

    def test_expired_entry_dropped_not_sent(self):
        ilink._save_outbox([
            {"id": "old", "to": "u1", "kind": "text", "text": "stale",
             "key": "k-old", "attempts": 1,
             "enqueued_at": int(time.time()) - ilink.OUTBOX_MAX_AGE_SECS - 1},
        ])
        with mock.patch.object(ilink, "api") as api_mock:
            code, out = _run(ilink.cmd_outbox_flush)
        api_mock.assert_not_called()
        self.assertEqual(code, 0)
        self.assertIn("OUTBOX_DROPPED_EXPIRED:old", out)
        self.assertEqual(ilink._load_outbox(), [])

    def test_no_context_token_queues(self):
        with open(ilink.CONTACTS_FILE, "w") as f:
            json.dump({}, f)
        code, out = _run(ilink.cmd_proactive, "u1", "queued text")
        self.assertEqual(code, 1)
        self.assertIn("NO_CONTEXT_TOKEN", out)
        self.assertIn("PROACTIVE_QUEUED:", out)
        self.assertEqual(len(ilink._load_outbox()), 1)

    def test_same_key_not_queued_twice(self):
        with mock.patch.object(ilink, "api", return_value=dict(PREPARE_FAILED)), \
                mock.patch.object(ilink.time, "sleep", lambda s: None):
            _run(ilink.cmd_proactive, "u1", "hello", key="feed-1")
            code, out = _run(ilink.cmd_proactive, "u1", "hello", key="feed-1")
        self.assertIn("already queued", out)
        self.assertEqual(len(ilink._load_outbox()), 1)

    def test_aging_warning_printed(self):
        with open(ilink.CONTACTS_FILE, "w") as f:
            json.dump({"u1": {"context_token": "ctx-1",
                              "updated_at": int(time.time()) - 5 * 3600}}, f)
        with mock.patch.object(ilink, "api", return_value=dict(OK)):
            code, out = _run(ilink.cmd_proactive, "u1", "hi")
        self.assertEqual(code, 0)
        self.assertIn("CONTEXT_TOKEN_AGING:age_secs=", out)
        self.assertIn("PROACTIVE_OK", out)

    def test_pacing_waits_between_sends(self):
        os.environ["ILINK_PROACTIVE_MIN_INTERVAL_SECS"] = "0.4"
        with open(ilink.PROACTIVE_PACE_FILE, "w") as f:
            json.dump({"last_send_at": time.time()}, f)
        start = time.time()
        ilink._pace_proactive_send()
        self.assertGreaterEqual(time.time() - start, 0.35)


if __name__ == "__main__":
    unittest.main()
