"""Backbone registry and token-level reasoning-format helpers.

Every query is built at the TOKEN level from the stored original generation:
    prompt_ids + output_ids[:reason_end] + tok(close + cue)
so the reasoning prefix is byte-identical to what the model produced
(no re-segmentation, no left truncation) and the vLLM prefix cache is reused.

Formats
  think    Qwen3: reasoning inside <think> ... </think>
  harmony  gpt-oss: reasoning in the `analysis` channel, answer in the `final` channel
  plain    instruct models (Llama-3.1, Ministral): chain of thought in the response; the
           reasoning body is the response up to the line holding the first \\boxed{}

Prompts are built as token ids from the chat template (tokenize=True): re-encoding a
rendered template string is not safe for every tokenizer (Ministral's tekken backend
encodes [INST] as text).
"""

from __future__ import annotations

from dataclasses import dataclass

from prefixq.config import model_path


@dataclass(frozen=True)
class Backbone:
    key: str  # short key embedded in cache tags, e.g. math500_qwen8b_k8
    name: str  # folder under MODELS_ROOT
    fmt: str  # "think" | "harmony" | "plain"
    end_marker: str  # string that terminates the reasoning body in the raw output
    reason_open: str  # string that opens an (empty) reasoning block
    close: str  # appended after the reasoning body, before the answer cue
    max_model_len: int
    template_kwargs: tuple[tuple[str, object], ...] = ()
    max_new: int = 32768  # generation budget (new tokens)
    llm_kwargs: tuple[tuple[str, object], ...] = ()


THINK = dict(fmt="think", end_marker="</think>", reason_open="<think>\n", close="</think>\n\n", max_model_len=40960)
PLAIN = dict(fmt="plain", end_marker="\\boxed{", reason_open="", close="", max_model_len=32768, max_new=16384)
BACKBONES = {
    "qwen8b": Backbone("qwen8b", "Qwen3-8B", **THINK, template_kwargs=(("enable_thinking", True),)),
    "llama8b": Backbone("llama8b", "Llama-3.1-8B-Instruct", **PLAIN),
    "ministral8b": Backbone(
        "ministral8b",
        "Ministral-8B-Instruct-2410",
        **PLAIN,
        llm_kwargs=(("tokenizer_mode", "mistral"), ("config_format", "mistral"), ("load_format", "mistral")),
    ),
    "gptoss20b": Backbone(
        "gptoss20b",
        "gpt-oss-20b",
        fmt="harmony",
        end_marker="<|end|>",
        reason_open="<|channel|>analysis<|message|>",
        close="<|end|><|start|>assistant<|channel|>final<|message|>",
        max_model_len=40960,
        template_kwargs=(("reasoning_effort", "medium"),),
    ),
    # held-out models (not used to design PrefixQ; one trace per question)
    "qwen32b": Backbone("qwen32b", "Qwen3-32B", **THINK, template_kwargs=(("enable_thinking", True),)),
    "gptoss120b": Backbone(
        "gptoss120b",
        "gpt-oss-120b",
        fmt="harmony",
        end_marker="<|end|>",
        reason_open="<|channel|>analysis<|message|>",
        close="<|end|><|start|>assistant<|channel|>final<|message|>",
        max_model_len=40960,
        template_kwargs=(("reasoning_effort", "medium"),),
    ),
    "falcon3": Backbone("falcon3", "Falcon3-7B-Instruct", **PLAIN),
    # GLM-Z1-9B-0414: its chat template already opens <think> in the generation prompt
    "glmz1": Backbone("glmz1", "GLM-Z1-9B-0414", **{**THINK, "max_model_len": 32768}, max_new=30000),
    # DeepSeek-R1-Distill-Qwen-7B: reasoning-distilled; its chat template already opens <think>
    "r1q7": Backbone("r1q7", "DeepSeek-R1-Distill-Qwen-7B", **{**THINK, "max_model_len": 32768}, max_new=30000),
    # frozen-method prospective held-out models (new families; added after the method was fixed)
    "phi4mr": Backbone("phi4mr", "Phi-4-mini-reasoning", **{**THINK, "max_model_len": 32768}, max_new=30000),
    "smollm3": Backbone("smollm3", "SmolLM3-3B", **{**THINK, "max_model_len": 32768}, max_new=30000, template_kwargs=(("enable_thinking", True),)),
    "granite33": Backbone("granite33", "granite-3.3-8b-instruct", **PLAIN),
    # small open reader for cross-model prefix queries
    "qwen1b7": Backbone("qwen1b7", "Qwen3-1.7B", **THINK, template_kwargs=(("enable_thinking", True),)),
    # open-weight readers that answer the queries about the traces of a black-box API model (tags *_haiku_k4)
    "haiku": Backbone("haiku", "Qwen3-8B", **THINK, template_kwargs=(("enable_thinking", True),)),
    "haiku32": Backbone("haiku32", "Qwen3-32B", **THINK, template_kwargs=(("enable_thinking", True),)),
}

_MATH_OPENERS = {"", "\\[", "$$", "\\(", "\\begin{align*}", "\\begin{aligned}", "\\begin{equation*}"}

# special tokens that may trail the answer section in a raw (non-skipped) decode
_TRAILERS = ["<|im_end|>", "<|user|>", "<|endoftext|>", "<|return|>", "<|end|>", "<｜end▁of▁sentence｜>", "</s>", "<|end_of_text|>"]


def get(key: str) -> Backbone:
    return BACKBONES[key]


def from_tag(tag: str) -> Backbone | None:
    """Backbone of a cache tag (the key is one of its underscore-separated tokens)."""
    return next((b for b in BACKBONES.values() if b.key in tag.split("_")), None)


def resolve(key: str | None, tag: str) -> Backbone:
    """Backbone named by `key`, else the one embedded in `tag`."""
    bb = get(key) if key else from_tag(tag)
    if bb is None:
        raise ValueError(f"cannot infer the backbone of {tag!r}; pass --model")
    return bb


def load_tokenizer(bb: Backbone):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path(bb.name), trust_remote_code=True)


def make_llm(bb: Backbone, gpu_mem: float, seed: int = 1234, **kw):
    """vLLM engine for a backbone (model-specific loading options included)."""
    from vllm import LLM

    args = dict(
        model=model_path(bb.name),
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem,
        max_model_len=bb.max_model_len,
        seed=seed,
        enable_prefix_caching=True,
    )
    args.update(dict(bb.llm_kwargs))
    args.update(kw)
    return LLM(**args)


def prompt_ids(tok, bb: Backbone, messages) -> list[int]:
    """Chat-template token ids ending at the assistant generation prompt (reasoning on)."""
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **dict(bb.template_kwargs))
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def encode(tok, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False)


def direct_ids(tok, bb: Backbone, messages) -> list[int]:
    """Prompt with an EMPTY reasoning block, ready for an answer cue (question-only
    query, P(True), verbalized confidence). Opens the block only if the template
    has not already."""
    ids = prompt_ids(tok, bb, messages)
    if bb.fmt == "plain":
        return ids
    opened = tok.decode(ids[-8:], skip_special_tokens=False).rstrip().endswith(bb.reason_open.strip())
    return ids + encode(tok, ("" if opened else bb.reason_open) + bb.close)


def reasoning_end_char(bb: Backbone, raw: str) -> int | None:
    """Char offset where the reasoning body ends in the raw output, or None if the
    reasoning never closed (truncated generation / no boxed answer for plain CoT)."""
    i = raw.find(bb.end_marker)
    if i < 0:
        return None
    if bb.fmt == "plain":  # cut before the line that states the answer,
        c = raw.rfind("\n", 0, i) + 1  # and before any display-math opener lines
        while c > 0:
            prev = raw.rfind("\n", 0, c - 1) + 1
            if raw[prev:c].strip() in _MATH_OPENERS:
                c = prev
            else:
                break
        return c
    return i


def reasoning_body(bb: Backbone, raw: str) -> str:
    """Reasoning text of a raw output (all of it when the reasoning never closed)."""
    c = reasoning_end_char(bb, raw)
    return raw[:c] if c is not None else raw


def final_section(bb: Backbone, raw: str) -> str:
    """The returned answer section (post-reasoning), special tokens stripped."""
    if bb.fmt == "harmony":
        tag = "<|channel|>final<|message|>"
        i = raw.rfind(tag)
        if i < 0:
            return ""
        out = raw[i + len(tag) :]
    elif bb.fmt == "plain":
        c = reasoning_end_char(bb, raw)
        out = raw[c:] if c is not None else raw  # no boxed answer: let extraction fall back
    else:
        i = raw.find(bb.end_marker)
        if i < 0:
            return ""
        out = raw[i + len(bb.end_marker) :]
    for t in _TRAILERS:
        out = out.split(t)[0]
    return out.strip()


def final_for(bb: Backbone, raw: str, finish) -> str:
    """Returned answer section; empty for a generation cut off before it answered."""
    closed = reasoning_end_char(bb, raw) is not None
    return final_section(bb, raw) if (closed or finish != "length") else ""


def token_cut(tok, ids: list[int], char_end: int) -> int:
    """Largest k such that decode(ids[:k]) has length <= char_end (binary search).
    With a single-token end marker this is exactly the marker position."""
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tok.decode(ids[:mid], skip_special_tokens=False)) <= char_end:
            lo = mid
        else:
            hi = mid - 1
    return lo


def reasoning_prefix(tok, bb: Backbone, out_ids: list[int], raw: str) -> tuple[list[int], bool]:
    """Output token ids of the completed reasoning body (+ any sub-token remainder
    re-encoded) and whether the reasoning closed on its own."""
    c = reasoning_end_char(bb, raw)
    if c is None:
        return list(out_ids), False
    k = token_cut(tok, out_ids, c)
    rest = raw[len(tok.decode(out_ids[:k], skip_special_tokens=False)) : c]
    return list(out_ids[:k]) + (encode(tok, rest) if rest else []), True
