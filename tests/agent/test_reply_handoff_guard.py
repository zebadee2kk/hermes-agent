"""A final reply laid out as a compaction handoff is neither saved nor sent (hermes-mgmt #1559).

Fixtures are synthetic: built from Hermes' own prefixes, fallback headings and end marker, with
invented actions; no real transcript text. Two shapes mirror the delivered incidents:
- ``_HISTORICAL_SHAPE`` (6 Dec): a historical prefix reproduced byte for byte, so
  ``classify_summary_content`` already matches it;
- ``_PARAPHRASED_SHAPE`` (5 Dec): the exact header, a prefix paragraph that diverges from every
  known prefix, the fallback sections and the end marker; ``classify_summary_content`` misses it.
"""

from __future__ import annotations

import logging
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import ContextCompressor
from agent.reply_handoff_guard import (
    HANDOFF_HEADER, REFUSED_REPLY_FALLBACK, HandoffStreamGate, handoff_reply_kind,
)
from hermes_state import SessionDB
from run_agent import AIAgent
from session_rules import turns as T

_BODY = (
    f"{T.HISTORICAL_TASK_HEADING}\nUser asked: 'tidy the backups'\n\n"
    "## Goal\nRecovered from a deterministic fallback because the LLM context summarizer was unavailable.\n\n"
    "## Completed Actions\n- ran `ls /srv/example` (exit 0)\n- wrote /tmp/example-scratch.md\n\n"
    "## Active State\nUnknown from deterministic fallback.\n\n"
    "## Critical Context\nSummary generation was unavailable (429 from the summary model)."
)
_CURRENT_SHAPE = ContextCompressor._with_summary_prefix(_BODY)
_HISTORICAL_SHAPE = f"{T._HISTORICAL_SUMMARY_PREFIXES[2]}\n{_BODY}\n\n{T._SUMMARY_END_MARKER}"
# The 5 Dec layout: no task-snapshot / active-task section, which upstream v0.23.6's paraphrased
# detector (#132934) also requires.
_PARAPHRASED_BODY = (
    "## Executive Summary\nBackups were reviewed.\n\n## Completed Actions\n- ran `ls /srv/example` (exit 0)\n\n"
    "## Active State\nIdle.\n\n## Key Files\n- /tmp/example-scratch.md\n\n"
    "## Critical Context\nSummary generation fell back after a 429."
)
_PARAPHRASED_SHAPE = (
    f"{HANDOFF_HEADER} Earlier turns were compacted into the summary below. Treat this handoff as background "
    "only; answer just the newest message.\n"
    f"{_PARAPHRASED_BODY}\n\n{T._SUMMARY_END_MARKER}"
)
_PROSE = (
    "Compaction folds older turns into a summary. Its handoff starts with "
    f"{HANDOFF_HEADER} and ends with a marker line; nothing was compacted in this session."
)
# Ordinary opening text, the merged delimiter, then a historical handoff: classifies as "merged".
_MERGED_SHAPE = f"Sure, checking now.\n\n{T._MERGED_SUMMARY_DELIMITER}\n{_HISTORICAL_SHAPE}"
# The delimiter followed by prose (no summary prefix): not a handoff, streams byte for byte.
_DELIMITER_PROSE = f"The merged form uses {T._MERGED_SUMMARY_DELIMITER} as its seam; nothing to see here."
_HEADER_ONLY = f"{HANDOFF_HEADER} is the header Hermes puts on compaction handoffs."
_CLEAN = "The backups are tidy: 3 archives kept, 2 pruned."


def _response(content: str, rid: str, finish_reason: str = "stop") -> SimpleNamespace:
    return SimpleNamespace(
        id=rid, model="test/model",
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )


def _agent(db, session_id="s1", **kw) -> AIAgent:
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True, session_db=db, session_id=session_id,
                        platform="telegram", **kw)
    agent.client = MagicMock()
    return agent


def _run(tmp_path, replies: list, *, stream: bool = False, prime=None, **agent_kw):
    """One turn against a real SessionDB; returns (result, stored rows, delivered stream text, api calls).
    A reply is its text, or ``(text, finish_reason)``."""
    db_path = tmp_path / "state.db"
    db = SessionDB(db_path)
    deltas: list[str] = []
    try:
        db.create_session(session_id="s1", source="telegram", model="test/model")
        agent = _agent(db, stream_delta_callback=deltas.append if stream else None, **agent_kw)
        if prime is not None:  # state left by an earlier turn; what it streamed is not counted
            prime(agent)
            deltas.clear()
        responses = [
            _response(*(r if isinstance(r, tuple) else (r,))[:1], f"gen-{i}", *(r[1:] if isinstance(r, tuple) else ()))
            for i, r in enumerate(replies)
        ]
        calls = {"n": 0}

        if stream:
            def _fake_stream(api_kwargs, **_):
                resp = responses[calls["n"]]
                calls["n"] += 1
                text = resp.choices[0].message.content
                for i in range(0, len(text), 7):  # arbitrary chunking
                    agent._fire_stream_delta(text[i:i + 7])
                return resp
            agent._interruptible_streaming_api_call = _fake_stream
        else:
            def _create(*_a, **_k):
                calls["n"] += 1
                return responses[calls["n"] - 1]
            agent.client.chat.completions.create.side_effect = _create
        result = agent.run_conversation("are the backups ok?")
    finally:
        db.close()
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(
            "SELECT role, content, reasoning, reasoning_content, reasoning_details, codex_message_items "
            "FROM messages WHERE session_id='s1' ORDER BY id"
        ).fetchall()
    finally:
        con.close()
    return result, rows, "".join(d for d in deltas if isinstance(d, str)), calls["n"]


def _carries_handoff(value) -> bool:
    return isinstance(value, str) and any(
        token in value
        for token in (HANDOFF_HEADER, T._SUMMARY_END_MARKER, T._MERGED_SUMMARY_DELIMITER, T.LEGACY_SUMMARY_PREFIX)
    )


def _assert_no_handoff_anywhere(result, rows, streamed):
    assert not _carries_handoff(result["final_response"])
    for message in result["messages"]:
        assert not any(_carries_handoff(v) for v in message.values()), message.get("role")
    for row in rows:
        assert not any(_carries_handoff(v) for v in row), row[0]
    assert not _carries_handoff(streamed)


# ── detector ────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text, kind", [
    (_CURRENT_SHAPE, "standalone"),
    (_HISTORICAL_SHAPE, "standalone"),
    (_PARAPHRASED_SHAPE, "header_end_marker"),
    ("\n  " + _PARAPHRASED_SHAPE, "header_end_marker"),
], ids=["current", "historical-6dec", "paraphrased-5dec", "leading-space"])
def test_detector_matches_both_incident_shapes(text, kind):
    assert handoff_reply_kind(text) == kind


def test_paraphrased_shape_is_missed_by_classify_alone():
    assert T.classify_summary_content(_PARAPHRASED_SHAPE) is None


@pytest.mark.parametrize("text", [
    _PROSE, _HEADER_ONLY, _CLEAN, f"Quote: {HANDOFF_HEADER}\n{T._SUMMARY_END_MARKER}",
    "IMPORTANT: back up first.", "System: all good.",
], ids=["prose", "header-only", "clean", "quoted-frame", "important", "system"])
def test_detector_leaves_ordinary_replies_alone(text):
    assert handoff_reply_kind(text) is None


# ── turn end: saved / sent ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fake", [_HISTORICAL_SHAPE, _PARAPHRASED_SHAPE], ids=["historical-6dec", "paraphrased-5dec"])
def test_handoff_reply_is_retried_and_the_clean_answer_delivered(tmp_path, fake, caplog):
    with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
        result, rows, streamed, calls = _run(tmp_path, [fake, _CLEAN])
    assert calls == 2
    assert result["final_response"] == _CLEAN
    assert [r[:2] for r in rows] == [("user", "are the backups ok?"), ("assistant", _CLEAN)]
    _assert_no_handoff_anywhere(result, rows, streamed)
    warning = [r.getMessage() for r in caplog.records if "compaction-handoff-shaped" in r.getMessage()]
    assert len(warning) == 1 and "session=s1" in warning[0] and "generation=gen-0" in warning[0]
    assert "retrying" in warning[0] and "Completed Actions" not in warning[0]


def test_double_failure_saves_and_sends_the_short_message(tmp_path):
    result, rows, streamed, calls = _run(tmp_path, [_HISTORICAL_SHAPE, _PARAPHRASED_SHAPE])
    assert calls == 2
    assert result["final_response"] == REFUSED_REPLY_FALLBACK
    assert [r[:2] for r in rows] == [("user", "are the backups ok?"), ("assistant", REFUSED_REPLY_FALLBACK)]
    _assert_no_handoff_anywhere(result, rows, streamed)


@pytest.mark.parametrize("reply", [_PROSE, _HEADER_ONLY], ids=["prose", "header-only"])
def test_prose_about_compaction_is_untouched(tmp_path, reply):
    result, rows, _streamed, calls = _run(tmp_path, [reply])
    assert calls == 1
    assert result["final_response"] == reply
    assert rows[-1][:2] == ("assistant", reply)


def test_retry_needs_budget_otherwise_the_short_message(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        db.create_session(session_id="s1", source="telegram", model="test/model")
        agent = _agent(db, max_iterations=1)
        agent.client.chat.completions.create.side_effect = [_response(_HISTORICAL_SHAPE, "gen-0"), _response(_CLEAN, "gen-1")]
        result = agent.run_conversation("are the backups ok?")
    finally:
        db.close()
    assert agent.client.chat.completions.create.call_count == 1
    assert result["final_response"] == REFUSED_REPLY_FALLBACK


# ── streaming: nothing goes out before the check ────────────────────────────────────────────


@pytest.mark.parametrize("fake", [_HISTORICAL_SHAPE, _PARAPHRASED_SHAPE], ids=["historical-6dec", "paraphrased-5dec"])
def test_streamed_handoff_never_reaches_the_stream(tmp_path, fake):
    result, rows, streamed, calls = _run(tmp_path, [fake, _CLEAN], stream=True)
    assert calls == 2
    assert result["final_response"] == _CLEAN
    assert streamed == _CLEAN
    _assert_no_handoff_anywhere(result, rows, streamed)


def test_streamed_double_failure_streams_nothing(tmp_path):
    result, rows, streamed, _calls = _run(tmp_path, [_HISTORICAL_SHAPE, _HISTORICAL_SHAPE], stream=True)
    assert result["final_response"] == REFUSED_REPLY_FALLBACK
    assert streamed == ""
    _assert_no_handoff_anywhere(result, rows, streamed)


@pytest.mark.parametrize("reply", [_PROSE, _HEADER_ONLY, _CLEAN, "[x] done", "[CONTEXT] fine"],
                         ids=["prose", "header-only", "clean", "bracket", "context-tag"])
def test_ordinary_replies_stream_byte_identical(tmp_path, reply):
    result, _rows, streamed, _calls = _run(tmp_path, [reply], stream=True)
    assert result["final_response"] == reply
    assert streamed == reply


@pytest.mark.parametrize("step", [1, 2, 5, 37, 400])
def test_gate_releases_on_divergence_under_any_chunking(step):
    text = "[CONTEXT COMPACTION — not a handoff] just prose."
    gate = HandoffStreamGate()
    out = "".join(gate.feed(text[i:i + step]) for i in range(0, len(text), step))
    assert out == text and not gate.holding


def test_gate_holds_a_full_header_until_settled():
    gate = HandoffStreamGate()
    assert gate.feed("\n" + HANDOFF_HEADER[:10]) == ""
    assert gate.feed(HANDOFF_HEADER[10:] + " body") == ""
    assert gate.feed(" more") == "" and gate.holding
    assert gate.release() == "\n" + HANDOFF_HEADER + " body more"
    assert gate.feed("tail") == "tail"


def test_gate_stays_closed_after_a_refusal():
    gate = HandoffStreamGate()
    gate.feed(HANDOFF_HEADER + " body")
    gate.drop()
    assert gate.feed("scrubber tail") == "" and not gate.holding
    assert gate.end_of_response() == ""


def test_refused_reply_tail_flushed_at_the_next_request_never_streams(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    deltas: list = []
    try:
        agent = _agent(db, stream_delta_callback=deltas.append)
        agent._reset_stream_delivery_tracking()
        agent._fire_stream_delta(_HISTORICAL_SHAPE)
        agent._settle_handoff_stream_hold(accepted=False)
        scrubber = MagicMock()
        scrubber.flush.return_value = "tail of the refused reply"
        agent._stream_context_scrubber, agent._stream_think_scrubber = scrubber, None
        agent._reset_stream_delivery_tracking()  # the retry's request
        agent._stream_context_scrubber = None
        agent._fire_stream_delta(_CLEAN)
    finally:
        db.close()
    assert "".join(d for d in deltas if isinstance(d, str)) == _CLEAN


def test_gate_end_of_response_releases_a_short_probe_and_drops_a_match():
    probe = HandoffStreamGate()
    probe.feed("[CONT")
    assert probe.end_of_response() == "[CONT"
    matched = HandoffStreamGate()
    matched.feed(HANDOFF_HEADER)
    assert matched.end_of_response() == ""


# ── split across length continuations (review round 1) ──────────────────────────────────────

_SPLIT_AT = len(_PARAPHRASED_SHAPE) // 2


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])
def test_handoff_split_across_a_length_continuation_is_refused_whole(tmp_path, stream):
    head, tail = _PARAPHRASED_SHAPE[:_SPLIT_AT], _PARAPHRASED_SHAPE[_SPLIT_AT:]
    assert handoff_reply_kind(tail) is None  # the closing piece alone looks ordinary
    result, rows, streamed, calls = _run(tmp_path, [(head, "length"), tail, _CLEAN], stream=stream)
    assert calls == 3
    assert result["final_response"] == _CLEAN
    assert [r[:2] for r in rows] == [("user", "are the backups ok?"), ("assistant", _CLEAN)]
    _assert_no_handoff_anywhere(result, rows, streamed)
    if stream:
        assert streamed == _CLEAN


def test_split_handoff_twice_ends_on_the_short_message(tmp_path):
    head, tail = _HISTORICAL_SHAPE[:_SPLIT_AT], _HISTORICAL_SHAPE[_SPLIT_AT:]
    result, rows, streamed, calls = _run(
        tmp_path, [(head, "length"), tail, (head, "length"), tail], stream=True)
    assert calls == 4
    assert result["final_response"] == REFUSED_REPLY_FALLBACK
    assert [r[:2] for r in rows] == [("user", "are the backups ok?"), ("assistant", REFUSED_REPLY_FALLBACK)]
    assert streamed == ""
    _assert_no_handoff_anywhere(result, rows, streamed)


def test_an_ordinary_reply_split_across_a_length_continuation_is_kept(tmp_path):
    head, tail = "The backups are tidy: 3 archives", " kept, 2 pruned."
    result, rows, streamed, calls = _run(tmp_path, [(head, "length"), tail], stream=True)
    assert calls == 2
    assert "3 archives" in result["final_response"] and "2 pruned" in result["final_response"]
    assert rows[-1][0] == "assistant" and "2 pruned" in rows[-1][1]
    assert "3 archives" in streamed and "2 pruned" in streamed


# ── merged handoff behind ordinary opening text (review round 1) ────────────────────────────


def test_merged_shape_classifies_as_merged():
    assert handoff_reply_kind(_MERGED_SHAPE) == "merged"


def test_streamed_merged_handoff_never_reaches_the_stream(tmp_path):
    result, rows, streamed, calls = _run(tmp_path, [_MERGED_SHAPE, _CLEAN], stream=True)
    assert calls == 2
    assert result["final_response"] == _CLEAN
    _assert_no_handoff_anywhere(result, rows, streamed)
    # Only the ordinary opening text went out before the delimiter, then the clean retry.
    assert streamed == "Sure, checking now.\n\n" + _CLEAN


def test_delimiter_in_ordinary_prose_streams_byte_identical(tmp_path):
    result, _rows, streamed, _calls = _run(tmp_path, [_DELIMITER_PROSE], stream=True)
    assert result["final_response"] == _DELIMITER_PROSE
    assert streamed == _DELIMITER_PROSE


@pytest.mark.parametrize("step", [1, 2, 3, 7, 13, 48, 400])
def test_gate_holds_the_merged_delimiter_under_any_chunking(step):
    gate = HandoffStreamGate()
    out = "".join(gate.feed(_MERGED_SHAPE[i:i + step]) for i in range(0, len(_MERGED_SHAPE), step))
    assert out == "Sure, checking now.\n\n"
    assert gate.holding
    gate.drop()
    assert gate.end_of_response() == ""


@pytest.mark.parametrize("step", [1, 2, 5, 400])
def test_gate_releases_a_partial_delimiter_that_diverges(step):
    text = "See [END OF PRIOR CONTEXT notes] and [END of it."
    gate = HandoffStreamGate()
    out = "".join(gate.feed(text[i:i + step]) for i in range(0, len(text), step))
    out += gate.end_of_response()
    assert out == text


# ── review round 1, follow-ups ──────────────────────────────────────────────────────────────


def _prime_carried(text):
    def prime(agent):
        agent._reset_stream_delivery_tracking()
        agent._fire_stream_delta(text)
        agent._carry_handoff_stream_hold()  # cut off, but the turn ended before the continuation
    return prime


@pytest.mark.parametrize("left, replies", [
    ("An ordinary opening that was cut off", [_HISTORICAL_SHAPE, _CLEAN]),  # an open gate would pass it
    (HANDOFF_HEADER + " stale held piece", [_CLEAN]),  # a matched gate would release it with this reply
], ids=["open-gate", "matched-gate"])
def test_a_carry_the_turn_never_continued_does_not_leak_into_the_next_turn(tmp_path, left, replies):
    result, rows, streamed, calls = _run(tmp_path, replies, stream=True, prime=_prime_carried(left))
    assert calls == len(replies)
    assert result["final_response"] == _CLEAN
    assert streamed == _CLEAN
    _assert_no_handoff_anywhere(result, rows, streamed)


@pytest.mark.parametrize("budget", [None, 1], ids=["retry-then-refuse", "no-budget"])
def test_streamed_merged_refusal_still_ends_on_the_short_message(tmp_path, budget):
    kw = {"max_iterations": budget} if budget else {}
    result, rows, streamed, calls = _run(tmp_path, [_MERGED_SHAPE, _MERGED_SHAPE], stream=True, **kw)
    assert calls == (1 if budget else 2)
    assert result["final_response"] == REFUSED_REPLY_FALLBACK
    assert not result.get("response_previewed")
    assert [r[:2] for r in rows] == [("user", "are the backups ok?"), ("assistant", REFUSED_REPLY_FALLBACK)]
    assert streamed.replace("Sure, checking now.\n\n", "") == ""  # only the ordinary opening text
    _assert_no_handoff_anywhere(result, rows, streamed)


def test_a_handoff_cut_off_at_the_continuation_ceiling_is_replaced(tmp_path):
    quarter = len(_HISTORICAL_SHAPE) // 4
    pieces = [_HISTORICAL_SHAPE[i * quarter:(i + 1) * quarter if i < 3 else None] for i in range(4)]
    result, rows, streamed, calls = _run(tmp_path, [(p, "length") for p in pieces] + [_CLEAN], stream=True)
    assert calls == 4  # the ceiling: no fifth call
    assert result["final_response"] == REFUSED_REPLY_FALLBACK
    assert rows[-1][:2] == ("assistant", REFUSED_REPLY_FALLBACK)
    assert streamed == ""
    _assert_no_handoff_anywhere(result, rows, streamed)


# ── review round 2 ──────────────────────────────────────────────────────────────────────────


class _BadRequest(Exception):
    """A non-retryable provider error: the turn ends on the error path."""
    status_code = 400

    def __init__(self):
        super().__init__("Error code: 400 - invalid request")
        self.response = None
        self.body = {"error": {"message": "invalid request", "code": 400}}


_PAST_PREFIX = len(T._HISTORICAL_SUMMARY_PREFIXES[2]) + 40


def test_handoff_left_by_a_failed_continuation_is_never_saved_or_returned(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    calls = {"n": 0}
    try:
        db.create_session(session_id="s1", source="telegram", model="test/model")
        agent = _agent(db)

        def _create(*_a, **_k):
            calls["n"] += 1
            if calls["n"] == 1:  # cut off after the historical prefix; the continuation then fails
                return _response(_HISTORICAL_SHAPE[:_PAST_PREFIX], "gen-0", "length")
            raise _BadRequest()
        agent.client.chat.completions.create.side_effect = _create
        result = agent.run_conversation("are the backups ok?")
    finally:
        db.close()
    con = sqlite3.connect(tmp_path / "state.db")
    try:
        rows = con.execute("SELECT role, content FROM messages WHERE session_id='s1' ORDER BY id").fetchall()
    finally:
        con.close()
    assert calls["n"] == 2
    assert result["final_response"].startswith(REFUSED_REPLY_FALLBACK)
    assert rows == [("user", "are the backups ok?"), ("assistant", REFUSED_REPLY_FALLBACK)]
    _assert_no_handoff_anywhere(result, [(r[1],) for r in rows], "")


_LEGACY_SHAPE = f"{T.LEGACY_SUMMARY_PREFIX} {_BODY}\n\n{T._SUMMARY_END_MARKER}"


def test_streamed_legacy_handoff_never_reaches_the_stream(tmp_path):
    assert handoff_reply_kind(_LEGACY_SHAPE) == "standalone"
    result, rows, streamed, calls = _run(tmp_path, [_LEGACY_SHAPE, _CLEAN], stream=True)
    assert calls == 2
    assert result["final_response"] == _CLEAN
    assert streamed == _CLEAN
    _assert_no_handoff_anywhere(result, rows, streamed)


# ── review round 3: a held-output transform must not hide the handoff from the guard ────────

from tests.agent.test_hold_stream_exits import _TAGGING_PLUGIN, held  # noqa: E402,F401 (fixture)
from tests.fakes.fake_llm_provider import Error, Text  # noqa: E402
from tests.fixtures.storage_read import transcript_rows  # noqa: E402


@pytest.mark.parametrize("exit_path", ["continuation-error", "continuation-ceiling"])
def test_a_held_transform_does_not_hide_a_cut_off_handoff(held, exit_path):
    if exit_path == "continuation-error":
        script = [Text(_HISTORICAL_SHAPE[:_PAST_PREFIX], finish_reason="length"), Error(status=400, message="bad request")]
    else:
        quarter = len(_HISTORICAL_SHAPE) // 4
        script = [Text(_HISTORICAL_SHAPE[i * quarter:(i + 1) * quarter if i < 3 else None], finish_reason="length")
                  for i in range(4)]
    result, shown, displayed, _server, db = held(script, plugin_body=_TAGGING_PLUGIN)
    stored = [str(row) for row in transcript_rows(db, "held-exit")]
    assert REFUSED_REPLY_FALLBACK in result["final_response"]
    assert not _carries_handoff(result["final_response"])
    assert not any(_carries_handoff(row) for row in stored)
    assert not any(_carries_handoff(text) for text in shown)
    assert not _carries_handoff(str(displayed))
