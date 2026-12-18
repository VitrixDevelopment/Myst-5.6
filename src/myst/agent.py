"""Bounded model → tool → model orchestration for local and API providers."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from threading import Event

from myst.model_api import ProviderCancelled
from myst.tools import ToolBroker

_CONTROL_TOKENS = ("<pad>", "<bos>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>")
_LOCAL_TOOL_FENCE = re.compile(r"```myst-tool[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_LOCAL_TOOL_START = re.compile(r"```myst-tool\b", re.IGNORECASE)
_LOCAL_TOOL_MARKER = "```myst-tool"


class ToolLoopError(RuntimeError):
    def __init__(self, message: str, *, partial_text: str = "", tool_results: list | None = None):
        super().__init__(message)
        self.partial_text = partial_text
        self.tool_results = tool_results or []


def _tool_content(result: dict, local: bool) -> str:
    """Return bounded, valid JSON; never truncate serialized JSON mid-value."""

    def encode(value: dict) -> str:
        return json.dumps(value, allow_nan=False, separators=(",", ":"))

    def escape(content: str) -> str:
        if local:
            for token in _CONTROL_TOKENS:
                content = content.replace(token, "[escaped-chat-control-token]")
        return content

    fallback = {
        "status": "failed",
        "error": "Tool result exceeded the 60 KB safety limit or could not be encoded; narrow the request and retry.",
        "truncated": True,
    }
    if isinstance(result, dict):
        fallback.update({
            "tool_call_id": str(result.get("tool_call_id", ""))[:128],
            "name": str(result.get("name", ""))[:128],
        })
    try:
        content = escape(encode(result))
        if len(content.encode("utf-8")) > 60_000:
            raise ValueError("Tool result exceeds the byte limit.")
    except (ValueError, TypeError, RecursionError, OverflowError):
        content = escape(encode(fallback))
    if len(content.encode("utf-8")) > 60_000:
        content = encode({"status": "failed", "truncated": True})
    return content


def _result_view(result: dict) -> dict:
    """Keep persisted/SSE done events useful without unbounded tool payloads."""

    encoded = json.dumps(result, allow_nan=False, default=str)
    if len(encoded) <= 6000:
        return result
    return {
        "tool_call_id": result.get("tool_call_id"),
        "name": result.get("name"),
        "status": result.get("status"),
        "truncated": True,
        "preview": encoded[:6000],
    }


def _local_display_text(text: str, *, final: bool = False) -> str:
    """Hide complete tool fences and hold back partial fences while streaming."""

    cleaned = _LOCAL_TOOL_FENCE.sub("\n", text)
    if not final:
        start = _LOCAL_TOOL_START.search(cleaned)
        if start:
            cleaned = cleaned[:start.start()]
        else:
            # Hold any trailing prefix of the opening marker, even when the
            # provider splits backticks or the language name across deltas.
            lower = cleaned.lower()
            for size in range(min(len(cleaned), len(_LOCAL_TOOL_MARKER) - 1), 0, -1):
                if _LOCAL_TOOL_MARKER.startswith(lower[-size:]):
                    cleaned = cleaned[:-size]
                    break
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() if final else cleaned


def _join_rounds(completed: str, current: str) -> str:
    if not completed:
        return current
    if not current:
        return completed
    if completed[-1].isspace() or current[0].isspace():
        return completed + current
    return completed + "\n" + current


class ToolLoop:
    """Run native or local-fence tool calls after every model step.

    ``max_rounds`` counts tool-executing rounds; one final model step is allowed
    after them.  Thus the default four rounds permit at most five provider calls.
    """

    def __init__(self, broker: ToolBroker, *, auto_tools: bool = True, max_rounds: int = 4,
                 message_style: str = "openai", provider: str = "openai_compatible"):
        if message_style not in ("openai", "myst"):
            raise ValueError("Unknown tool message style.")
        self.broker = broker
        self.auto_tools = auto_tools is True
        self.max_rounds = min(6, max(1, int(max_rounds)))
        self.message_style = message_style
        self.provider = provider
        self.max_calls = self.max_rounds * 4

    def _done(self, text: str, finish_reason: str, round_index: int, results: list[dict],
              step: dict | None = None, warning: str | None = None) -> dict:
        step = step or {}
        metrics = step.get("metrics") if isinstance(step.get("metrics"), dict) else {}
        usage = step.get("usage") if isinstance(step.get("usage"), dict) else {}
        done = {
            "event": "done",
            "text": text,
            "finish_reason": finish_reason,
            "provider": self.provider,
            "model_steps": round_index + 1,
            "tool_rounds": min(round_index, self.max_rounds),
            "tool_results": [_result_view(result) for result in results],
            "usage": usage,
        }
        for key in ("prompt_tokens", "completion_tokens", "dropped_messages", "tokens_per_second",
                    "time_to_first_token_ms", "peak_vram_mb"):
            if key in metrics:
                done[key] = metrics[key]
            elif key in usage:
                done[key] = usage[key]
        if warning:
            done["warning"] = warning
        return done

    def run(self, messages: list[dict], complete: Callable, *, options: dict,
            cancel_event: Event | None = None, emit: Callable[[dict], None] | None = None) -> dict:
        cancel_event = cancel_event or Event()
        emit = emit or (lambda event: None)
        history = copy.deepcopy(messages)
        results: list[dict] = []
        total_calls = 0
        completed_text = ""
        definitions = self.broker.definitions() if self.auto_tools else []

        for round_index in range(self.max_rounds + 1):
            if cancel_event.is_set():
                return self._done(completed_text, "cancelled", round_index, results)
            emit({"event": "tool_round", "round": round_index, "status": "running",
                  "provider": self.provider, "tools_offered": len(definitions)})
            round_text = ""
            round_raw_text = ""
            round_emitted = False

            def on_token(delta: str, replace: bool = False, round_number: int = round_index,
                         completed_round_text: str = completed_text) -> None:
                nonlocal round_text, round_raw_text, round_emitted
                if not delta:
                    return
                if self.message_style == "myst":
                    round_raw_text = delta if replace else round_raw_text + delta
                    visible = _local_display_text(round_raw_text)
                    if visible == round_text and (round_emitted or not visible):
                        return
                    round_text = visible
                    emit({"event": "token", "text": _join_rounds(completed_round_text, round_text),
                          "replace": True, "round": round_number})
                    round_emitted = True
                    return

                round_text = delta if replace else round_text + delta
                full_text = _join_rounds(completed_round_text, round_text)
                if replace or not round_emitted:
                    # A replacement is relative to this model step, not to the
                    # whole conversation. Include earlier rounds in the snapshot.
                    emit({"event": "token", "text": full_text, "replace": True, "round": round_number})
                else:
                    emit({"event": "token", "text": delta, "replace": False, "round": round_number})
                round_emitted = True

            try:
                step = complete(
                    history,
                    tools=copy.deepcopy(definitions),
                    cancel_event=cancel_event,
                    on_token=on_token,
                    **options,
                )
            except ProviderCancelled:
                return self._done(_join_rounds(completed_text, round_text), "cancelled", round_index, results)
            except Exception as exc:
                raise ToolLoopError(
                    f"{type(exc).__name__}: {exc}",
                    partial_text=_join_rounds(completed_text, round_text),
                    tool_results=results,
                ) from exc

            if not isinstance(step, dict):
                raise ToolLoopError(
                    "Provider returned a malformed step; expected an object.",
                    partial_text=_join_rounds(completed_text, round_text), tool_results=results,
                )
            step_text = step.get("text", "")
            step_text = step_text if isinstance(step_text, str) else ""
            if self.message_style == "myst":
                raw_text = step.get("raw_text", step_text)
                raw_text = raw_text if isinstance(raw_text, str) else step_text
                final_round_text = _local_display_text(raw_text, final=True)
            else:
                final_round_text = step_text
            full_text = _join_rounds(completed_text, final_round_text)
            if final_round_text != round_text or (final_round_text and not round_emitted):
                emit({"event": "token", "text": full_text, "replace": True, "round": round_index})
                round_emitted = True
            round_text = final_round_text

            calls = step.get("tool_calls", [])
            if calls is None:
                calls = []
            if not isinstance(calls, list):
                raise ToolLoopError(
                    "Provider returned malformed tool_calls; expected a list.",
                    partial_text=full_text, tool_results=results,
                )
            emit({"event": "tool_step", "round": round_index, "status": "completed",
                  "finish_reason": step.get("finish_reason", "stop"), "tool_calls": len(calls)})
            if not calls:
                return self._done(full_text, str(step.get("finish_reason", "stop")), round_index, results, step)
            if not self.auto_tools:
                return self._done(full_text, "tool_calls_disabled", round_index, results, step,
                                  "The model requested tools while automatic tools were disabled; no tool was executed.")
            if round_index >= self.max_rounds or total_calls + len(calls) > self.max_calls:
                warning = (
                    f"Tool limit reached after {total_calls} call(s) and {round_index} tool round(s). "
                    "No further tool was executed; ask the model for a narrower request."
                )
                emit({"event": "tool_limit", "round": round_index, "detail": warning})
                return self._done(full_text, "tool_limit", round_index, results, step, warning)

            # Preserve the model's proposal in the next provider request. Local
            # checkpoints use their explicit fence; API providers use native calls.
            if self.message_style == "myst":
                raw_history = step.get("raw_text", step_text)
                history.append({"role": "assistant", "content": raw_history if isinstance(raw_history, str) else step_text})
            else:
                history.append({"role": "assistant", "content": step_text or None, "tool_calls": calls})
            emit({"event": "tool_calls", "round": round_index, "tool_calls": copy.deepcopy(calls),
                  "text": round_text})
            for call in calls:
                result = self.broker.execute(call)
                results.append(result)
                total_calls += 1
                content = _tool_content(result, self.message_style == "myst")
                function = call.get("function") if isinstance(call, dict) else {}
                function = function if isinstance(function, dict) else {}
                name = str(function.get("name", ""))
                call_id = str(call.get("id", "")) if isinstance(call, dict) else ""
                tool_message = {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}
                history.append(tool_message)
                emit({"event": "tool_result", "round": round_index, "call_id": call_id,
                      "name": name, "status": result.get("status", "failed"),
                      "result": _result_view(result)})
            # Every result is returned to the model before the next step. Display
            # text from this round remains visible while the next step streams.
            completed_text = full_text

        raise AssertionError("The bounded tool loop exited without a result.")


__all__ = ["ToolLoop", "ToolLoopError"]
