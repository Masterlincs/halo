#!/usr/bin/env python3
"""Real Inkling-2-Mini token counts for dataset rows (chat template + images).

Uses the release's own tokenizer.json and chat_template.jinja (data files,
no model code) from INKLING_TOKENIZER_DIR or pipeline/.inkling-tok/:

    mkdir -p .inkling-tok && for f in tokenizer.json chat_template.jinja; do
      curl -sSfL -o .inkling-tok/$f \
        https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/$f; done

Image parts expand to ceil(W/40) * ceil(H/40) tokens (Inkling2 processor:
40px patches; the template's one placeholder token is replaced by them).

Why: the old budget (1.3 x a regex word count) undercounts the real
tokenizer by up to 38% on build code (measured on data_sample: 6/300 rows
were over 7,000 real tokens, max 9,500), and Halo's VLM collator raises
on any row longer than max_length instead of truncating.

If the files are missing, count() falls back to FALLBACK_FACTOR x regex
estimate, which covers the worst ratio measured (1.80) -- conservative.
"""
import math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
TOK_DIR = os.environ.get("INKLING_TOKENIZER_DIR", os.path.join(HERE, ".inkling-tok"))
FALLBACK_FACTOR = 1.85
_TOK = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z0-9]")
_state = {}


def _load():
    if "ok" in _state:
        return _state["ok"]
    try:
        import jinja2, jinja2.ext, jinja2.nodes
        from tokenizers import Tokenizer

        class _Generation(jinja2.ext.Extension):
            """HF chat templates mark assistant spans with {% generation %}; render its body."""
            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
                return jinja2.nodes.Scope(body, lineno=lineno)

        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols", _Generation])

        def _raise(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        _state["tpl"] = env.from_string(open(os.path.join(TOK_DIR, "chat_template.jinja")).read())
        _state["tok"] = Tokenizer.from_file(os.path.join(TOK_DIR, "tokenizer.json"))
        _state["ok"] = True
    except Exception as e:  # missing files or libraries -> conservative fallback
        _state["ok"] = False
        _state["why"] = repr(e)[:200]
    return _state["ok"]


def available():
    return _load()


def describe():
    return ("real Inkling-2-Mini tokenizer (" + TOK_DIR + ")" if _load()
            else f"FALLBACK {FALLBACK_FACTOR} x regex estimate ({_state.get('why')})")


def image_tokens(w, h):
    return math.ceil(w / 40) * math.ceil(h / 40)


def count(messages, image_sizes=(), reasoning_effort="none"):
    """Total training tokens of one row: rendered chat template + expanded images."""
    imgs = sum(image_tokens(w, h) for w, h in image_sizes)
    if _load():
        text = _state["tpl"].render(messages=messages, reasoning_effort=reasoning_effort,
                                    add_generation_prompt=False)
        n = len(_state["tok"].encode(text, add_special_tokens=False).ids)
        return n + imgs - len(image_sizes)  # each image placeholder is replaced, not added
    words = 0
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            words += len(_TOK.findall(c))
        else:
            words += sum(len(_TOK.findall(p.get("text", ""))) for p in c if p.get("type") == "text")
    return int(FALLBACK_FACTOR * words) + 40 + imgs
