"""How a language model writes its reasoning and tool calls: the one thing the LLM server needs to know per model family.

The server calls these methods on `model._qv_chat_format` and nothing else; it has no model names in its code. This
class is the convention of the Qwen-family templates, the default for a model whose adapter sets no format:

    reasoning   the prompt opens <think> (enable_thinking=True), the reply writes reasoning, then </think>, then the answer
    tool calls  <tool_call><function=NAME><parameter=K>v</parameter>...</function></tool_call>

A model with another convention subclasses it in qv_band/models/<name>/chat_format.py and its adapter sets
`model._qv_chat_format = TheFormat()` (Ripple: the reply opens its own <think>, Hermes JSON tool calls; Inkling: its own
channels).
"""
from __future__ import annotations

import json
import re
import time

THINK_PAIR = re.compile(r"<think>.*?</think>", re.DOTALL)
THINK_CLOSE = re.compile(r"^.*?</think>", re.DOTALL)        # the opening tag is in the PROMPT, not in the reply
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
FUNCTION = re.compile(r"<function=([^>]+)>\s*(.*?)\s*</function>", re.DOTALL)
PARAMETER = re.compile(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
CUT_OFF = ("[thinking was cut off before an answer was produced -- try again with a larger max_tokens, or --no-think]")


class ChatFormat:
    name = "qwen"

    def prepare_messages(self, msgs: list[dict]) -> list[dict]:
        """Messages as the model's chat template wants them (after the server turned tool-call arguments back into
        objects)."""
        return msgs

    def split(self, text: str) -> tuple[str | None, str, bool]:
        """(reasoning or None, answer, cut off inside reasoning) of a finished reply that writes its OWN reasoning
        channel. None: the reasoning was opened by the prompt (this format), the server splits at </think>."""
        return None, text, False

    def strip_reasoning(self, text: str) -> str:
        """The answer without the reasoning block. A reply with no </think> was cut off while reasoning: it says so
        instead of handing the scratchpad over as if it were the answer."""
        if THINK_PAIR.search(text):
            return THINK_PAIR.sub("", text).strip()
        if "</think>" in text:
            return THINK_CLOSE.sub("", text).strip()
        return CUT_OFF

    def parse_tool_calls(self, text: str) -> tuple[str, list[dict]]:
        """(text without the tool-call blocks, OpenAI tool_calls with arguments as a JSON string). Values that parse
        as JSON are kept structured, anything else is a string, as the template does in reverse."""
        calls: list[dict] = []

        def consume(m: re.Match) -> str:
            fm = FUNCTION.search(m.group(1))
            if not fm:
                return ""
            args: dict = {}
            for pname, pval in PARAMETER.findall(fm.group(2)):
                pval = pval.strip()
                try:
                    args[pname.strip()] = json.loads(pval)
                except (json.JSONDecodeError, ValueError):
                    args[pname.strip()] = pval
            calls.append({"id": f"call_{len(calls)}_{int(time.time() * 1000)}", "type": "function",
                          "function": {"name": fm.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
            return ""

        return TOOL_CALL.sub(consume, text).strip(), calls

    def new_stream_gate(self):
        """A gate that turns the model's own channels into reasoning, "</think>", answer while streaming; None when the
        reply is already reasoning then </think> then answer (this format)."""
        return None


DEFAULT = ChatFormat()


def of(model) -> ChatFormat:
    """The chat format of a loaded model (its adapter's, or the default)."""
    return getattr(model, "_qv_chat_format", None) or DEFAULT
