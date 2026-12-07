"""Refuse a final reply that is a compaction handoff the model wrote itself.

A model can answer a turn with text laid out as Hermes' own compaction handoff (the
``[CONTEXT COMPACTION — REFERENCE ONLY]`` frame, invented "completed actions", the end marker),
even when no compaction ran. Saved, that row reads back as a real handoff
(``is_compaction_summary_message``); delivered, the user gets a false status report instead of
an answer. ``finish_text_response`` checks the accepted text before any row is built or flushed
(retry once, then a short plain message); ``HandoffStreamGate`` holds a streamed reply while it
could still be that frame, so nothing of it reaches a stream consumer before the check.

The match is deliberately narrow: the reply must classify as a summary
(``classify_summary_content``), or open with the exact bracketed header *and* carry the summary
end marker (a model paraphrasing the prefix paragraph keeps both). Prose that discusses
compaction, or merely mentions the header, passes. ``CONTROL_FRAME_OPENERS`` is not used.
"""

from __future__ import annotations

from typing import Any, Optional

from session_rules.turns import (
    LEGACY_SUMMARY_PREFIX, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, _content_text_for_contains,
    classify_summary_content,
)

HANDOFF_HEADER = "[CONTEXT COMPACTION — REFERENCE ONLY]"
# The openers a stream is held on; every SUMMARY_PREFIX generation starts with HANDOFF_HEADER.
_STREAM_OPENERS = (HANDOFF_HEADER, LEGACY_SUMMARY_PREFIX)

REFUSED_REPLY_FALLBACK = "I couldn't produce an answer — please resend your message."


def handoff_reply_kind(content: Any) -> Optional[str]:
    """``"standalone"`` / ``"merged"`` (``classify_summary_content``), ``"header_end_marker"``
    (exact header first, end marker anywhere), or None for an ordinary reply."""
    kind = classify_summary_content(content)
    if kind is not None:
        return kind
    text = _content_text_for_contains(content).lstrip()
    if text.startswith(HANDOFF_HEADER) and _SUMMARY_END_MARKER in text:
        return "header_end_marker"
    return None


def _partial_suffix_len(text: str, token: str) -> int:
    """Length of the longest proper prefix of ``token`` that ``text`` ends with (0 if none)."""
    for size in range(min(len(text), len(token) - 1), 0, -1):
        if text.endswith(token[:size]):
            return size
    return 0


class HandoffStreamGate:
    """Per-response hold on streamed text (reset before every API request).

    While the left-stripped text so far is a proper prefix of a handoff opener, nothing is
    released. On divergence the held text is released and the gate opens. An open gate still
    watches for the merged delimiter: text that could be the start of it is withheld (across chunk
    boundaries), and once it appears the delimiter and everything after it are held. On a full
    opener or delimiter match the rest of the response stays held until ``finish_text_response``
    decides: accepted, the held text is released; refused, it is dropped and the gate stays closed
    for the rest of that response (its scrubber tails included). A length-truncated response hands
    its gate to the continuation request (``carry``), so a handoff split across responses stays held.
    """

    __slots__ = ("_held", "_state", "_carry")

    def __init__(self) -> None:
        self._held: list[str] = []
        self._state = "probing"  # "probing" -> "open" | "matched"; "open" -> "matched"; -> "closed"
        self._carry = False

    @property
    def holding(self) -> bool:
        return bool(self._held)

    @property
    def carrying(self) -> bool:
        return self._carry

    def feed(self, text: str) -> str:
        """Text to deliver now ("" while held)."""
        if not text:
            return text
        if self._state == "closed":
            return ""
        self._held.append(text)
        if self._state == "matched":
            return ""
        if self._state == "probing":
            candidate = "".join(self._held).lstrip()
            if not candidate:
                return ""
            if any(candidate.startswith(opener) for opener in _STREAM_OPENERS):
                self._state = "matched"
                return ""
            if any(opener.startswith(candidate) for opener in _STREAM_OPENERS):
                return ""
            self._state = "open"
        return self._scan_open()

    def _scan_open(self) -> str:
        """Open gate: pass text through, holding back the merged delimiter and anything after it."""
        buf = "".join(self._held)
        at = buf.find(_MERGED_SUMMARY_DELIMITER)
        if at >= 0:
            self._held, self._state = [buf[at:]], "matched"
            return buf[:at]
        keep = _partial_suffix_len(buf, _MERGED_SUMMARY_DELIMITER)
        self._held = [buf[len(buf) - keep:]] if keep else []
        return buf[:len(buf) - keep]

    def release(self) -> str:
        """Everything held, in order; the gate opens (it still watches for the merged delimiter)."""
        held, self._held, self._state, self._carry = "".join(self._held), [], "open", False
        return held

    def drop(self) -> None:
        """Discard everything held; nothing more of this response passes."""
        self._held, self._state, self._carry = [], "closed", False

    def carry(self) -> None:
        """The response was cut off (``finish_reason=length``) and continues in the next request:
        keep this gate, and whatever it holds, for that request instead of ending it."""
        if self._state != "closed":
            self._carry = True

    def continue_response(self) -> None:
        """The continuation request starts: the carried gate keeps holding as before."""
        self._carry = False

    def end_of_response(self) -> str:
        """At the next request: a probe that never resolved, or a withheld partial delimiter, is
        released (benign short text); a matched hold nobody accepted is dropped."""
        if self._state in ("matched", "closed"):
            self.drop()
            return ""
        return self.release()
