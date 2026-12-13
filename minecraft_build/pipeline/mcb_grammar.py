"""EBNF grammar for grammar-constrained decoding of mcb replies (vLLM structured_outputs / xgrammar).

What it guarantees: block names come from mcformat.vocab(); each block only takes the options it allows, in
canonical order (direction, axis, top|double, open, hanging), at most one of each kind; coordinates are 0-31;
`fill` has a symbol + 6 numbers; `set` has a symbol + 1-8 x y z triples (the training format); palette lines come
before build lines. What it cannot check (context-sensitive): that a used symbol was defined, symbols defined once,
doors two tall. An optional free-text preamble before the code block is allowed, so models that think in plain text
first (the base model) are not cut off; the tuned model answers directly.

Usage: python3 mcb_grammar.py > mcb.ebnf, or `import mcb_grammar; mcb_grammar.grammar()`.
"""
import collections
import hashlib

import mcformat

DIRS = ("front", "back", "left", "right")
AXES = ("x", "y", "z")


def _alt(words):
    return " | ".join(f'"{w}"' for w in words)


def _opts_rule(allowed):
    parts = []
    dirs = [d for d in DIRS if d in allowed]
    axes = [a for a in AXES if a in allowed]
    if dirs:
        parts.append(f'(":" ({_alt(dirs)}))?')
    if axes:
        parts.append(f'(":" ({_alt(axes)}))?')
    td = [o for o in ("top", "double") if o in allowed]
    if td:
        parts.append(f'(":" ({_alt(td)}))?')
    for o in ("open", "hanging"):
        if o in allowed:
            parts.append(f'(":{o}")?')
    return " ".join(parts)


def grammar(preamble=True):
    V = {k: v for k, v in mcformat.vocab().items() if k != "__walls__"}
    groups = collections.defaultdict(list)
    for name, opts in V.items():
        groups[tuple(o for o in mcformat.ORDER if o in opts)].append(name)
    lines = []
    head = 'root ::= think? "```mcb\\n" pal+ body+ "```"' if preamble else 'root ::= "```mcb\\n" pal+ body+ "```"'
    lines.append(head)
    lines.append('think ::= ([^`] | "`" [^`] | "``" [^`])+')
    lines.append('pal ::= sym " " spec "\\n"')
    lines.append('sym ::= [0-9A-Za-z] [0-9A-Za-z]?')
    specs = []
    for i, (opts, names) in enumerate(sorted(groups.items())):
        names.sort(key=lambda n: (-len(n), n))
        lines.append(f"names{i} ::= {_alt(names)}")
        o = _opts_rule(opts)
        specs.append(f"names{i} {o}".strip())
    lines.append("spec ::= " + " | ".join(f"({s})" for s in specs))
    lines.append('body ::= (fillln | setln) "\\n"')
    lines.append('fillln ::= "fill " bsym " " c " " c " " c " " c " " c " " c')
    lines.append('setln ::= "set " bsym trip (trip)? (trip)? (trip)? (trip)? (trip)? (trip)? (trip)?')
    lines.append('trip ::= " " c " " c " " c')
    lines.append('bsym ::= sym | "."')
    lines.append('c ::= [0-9] | [12] [0-9] | "3" [01]')
    return "\n".join(lines) + "\n"


def grammar_id(g=None):
    g = g or grammar()
    return "mcb-ebnf-" + hashlib.sha256(g.encode()).hexdigest()[:10]


if __name__ == "__main__":
    print(grammar(), end="")
