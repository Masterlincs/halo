"""Train Inkling-2 thinking segments under Halo 1.3.0 SFT.

Halo 1.3.0's completion-span masking ends a span only at EOS (<|content_model_end_sampling|>), so the
`<|message_model|><|content_thinking|>...<|end_message|>` segment the chat template writes before the answer is
masked (verified on Modal: only the <|content_text|> segment trained). This wraps build_training_labels: after
Halo's own labels, every thinking segment that starts with <|message_model|><|content_thinking|> is unmasked up to
and including its <|end_message|> (pad/image tokens stay masked). Everything else is untouched.
Apply with `import think_loss; think_loss.apply()` before the trainer builds its collator.

THINK_WEIGHT (env, default 1.0; v5e uses 0.15):
  Each thinking token in the body AND its closing `<|end_message|>` is kept as a target with probability
  THINK_WEIGHT (fresh draw every batch, so each epoch keeps different tokens). Including `<|end_message|>` in the
  same Bernoulli draw as the body eliminates the early-stopping bias that collapsed thinking length in v2.2 (where
  `<|end_message|>` was kept at 1.0 vs body at 0.2). The opening `<|message_model|><|content_thinking|>` markers,
  the entire `<|content_text|>` answer/code block, and EOS keep weight 1.0.

THINK_FOCUS_FILL_DOT (env, default 0; v5e sets 1):
  When enabled and THINK_WEIGHT < 1.0, any line inside the thinking body that contains `fill .` (interior-carve
  planning lines, both carved and naturally occurring) is kept at weight 1.0 so the carve-planning habit receives
  full gradient without biasing `<|end_message|>`.
"""
import os

import torch

_IGNORE = -100
_DEBUG = [int(os.environ.get("THINK_LOSS_DEBUG", "0") or 0)]
THINK_WEIGHT = float(os.environ.get("THINK_WEIGHT", "1.0") or 1.0)
THINK_FOCUS_FILL_DOT = int(os.environ.get("THINK_FOCUS_FILL_DOT", "0") or 0)
_STATS = {"body": 0, "body_kept": 0, "end": 0, "end_kept": 0, "focus_kept": 0}


def _log_spans(input_ids, labels, tokenizer):
    for r in range(labels.shape[0]):
        spans, cur = [], []
        for t, l in zip(input_ids[r].tolist(), labels[r].tolist()):
            if l != _IGNORE:
                cur.append(t)
            elif cur:
                spans.append(cur); cur = []
        if cur:
            spans.append(cur)
        n = int((labels[r] != _IGNORE).sum())
        txt = [tokenizer.decode(s) for s in spans]
        print(f"[think_loss] pid={os.getpid()} row={r} trained_tokens={n} spans={len(spans)} "
              f"has_thinking={any('<|content_thinking|>' in t for t in txt)} "
              f"has_user_or_system={any(('<|message_user|>' in t) or ('<|message_system|>' in t) for t in txt)}", flush=True)
        for t in txt[:4]:
            print(f"[think_loss]   span: {t[:180]!r} ... {t[-100:]!r}", flush=True)


def _find_fill_dot_token_ranges(row_ids, start, end, tokenizer):
    """Return list of (lo, hi) token index spans (within [start, end)) for lines in thinking containing 'fill .'."""
    if tokenizer is None or end <= start:
        return []
    # Fast decode of thinking body; only scan token boundaries if 'fill .' is present.
    body_ids = row_ids[start:end]
    text = tokenizer.decode(body_ids)
    if "fill ." not in text:
        return []
    # Map each token to its decoded piece to locate line boundaries cleanly.
    pieces = [tokenizer.decode([tid]) for tid in body_ids]
    ranges = []
    line_start = 0
    line_buf = []
    for idx, piece in enumerate(pieces):
        line_buf.append(piece)
        if "\n" in piece or idx == len(pieces) - 1:
            line_txt = "".join(line_buf)
            if "fill ." in line_txt:
                ranges.append((start + line_start, start + idx + 1))
            line_start = idx + 1
            line_buf = []
    return ranges


def _unmask_thinking(input_ids, labels, attention_mask, ids, think_weight=1.0, generator=None,
                     tokenizer=None, focus_fill_dot=False):
    marker, think, end = ids
    seq = input_ids.tolist()
    for r, row in enumerate(seq):
        i = 0
        n = len(row)
        while i < n - 1:
            if row[i] == marker and row[i + 1] == think:
                j = i + 2
                while j < n and row[j] != end:
                    j += 1
                if j < n:
                    for k in range(i, j + 1):
                        if attention_mask is None or attention_mask[r, k] != 0:
                            labels[r, k] = input_ids[r, k]
                    if think_weight < 1.0 and j >= i + 2:
                        # Subsample body AND closing <|end_message|> (i+2 .. j inclusive) with the SAME probability
                        # so P(stop_thinking) and P(continue_thinking) have identical expected gradient weight.
                        span_len = (j + 1) - (i + 2)
                        keep = torch.rand(span_len, generator=generator) < think_weight
                        seg = labels[r, i + 2:j + 1]
                        live = seg != _IGNORE
                        _STATS["body"] += int(live[:-1].sum())
                        _STATS["end"] += int(live[-1].item())
                        seg[~keep & live] = _IGNORE
                        _STATS["body_kept"] += int((seg[:-1] != _IGNORE).sum())
                        _STATS["end_kept"] += int((seg[-1] != _IGNORE).item())
                        if focus_fill_dot and j > i + 2:
                            for lo, hi in _find_fill_dot_token_ranges(row, i + 2, j, tokenizer):
                                for k in range(lo, hi):
                                    if attention_mask is None or attention_mask[r, k] != 0:
                                        if labels[r, k] == _IGNORE:
                                            _STATS["focus_kept"] += 1
                                        labels[r, k] = input_ids[r, k]
                i = j + 1
            else:
                i += 1
    return labels


def apply():
    import halo.data.completion_spans as cs
    orig = cs.build_training_labels
    if getattr(orig, "_think_loss", False):
        return

    def build_training_labels(input_ids, tokenizer, response_prompt_template, train_on_completions_only,
                              extra_ignore_token_ids=(), attention_mask=None, **kw):
        labels = orig(input_ids, tokenizer, response_prompt_template, train_on_completions_only,
                      extra_ignore_token_ids=extra_ignore_token_ids, attention_mask=attention_mask, **kw)
        if not train_on_completions_only:
            return labels
        ids = tuple(tokenizer.convert_tokens_to_ids(t) for t in ("<|message_model|>", "<|content_thinking|>", "<|end_message|>"))
        if any(x is None or x == tokenizer.unk_token_id for x in ids):
            return labels
        labels = _unmask_thinking(
            input_ids, labels, attention_mask, ids, THINK_WEIGHT,
            tokenizer=tokenizer, focus_fill_dot=bool(THINK_FOCUS_FILL_DOT),
        )
        for t in extra_ignore_token_ids:
            labels[input_ids == t] = _IGNORE
        if THINK_WEIGHT < 1.0 and _DEBUG[0] > 0:
            print(f"[think_loss] THINK_WEIGHT={THINK_WEIGHT} FOCUS_FILL_DOT={THINK_FOCUS_FILL_DOT} "
                  f"body={_STATS['body']} body_kept={_STATS['body_kept']} "
                  f"end={_STATS['end']} end_kept={_STATS['end_kept']} focus_restored={_STATS['focus_kept']} "
                  f"total_trained={int((labels != _IGNORE).sum())}", flush=True)
        if _DEBUG[0] > 0:
            _DEBUG[0] -= 1
            _log_spans(input_ids, labels, tokenizer)
        return labels

    build_training_labels._think_loss = True
    cs.build_training_labels = build_training_labels
    import importlib
    for mod in ("halo.data.collators.vlm", "halo.data.collators.text", "halo.data.collators"):
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue
        if getattr(m, "build_training_labels", None) is orig:
            m.build_training_labels = build_training_labels
