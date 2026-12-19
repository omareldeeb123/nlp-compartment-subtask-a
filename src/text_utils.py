import re


def find_compound(mod, head, text):
    """Return (start, end) of the compound, allowing plurals, hyphens and closed spellings."""
    if head.endswith("man"):
        head_re = re.escape(head[:-3]) + "m[ae]n"
    elif head.endswith("y"):
        head_re = re.escape(head[:-1]) + "(?:y|ies)"
    else:
        head_re = re.escape(head) + "(?:s|es)?"
    match = re.search(re.escape(mod) + r"[\s\-]*" + head_re, text, re.IGNORECASE)
    return match.span() if match else None


def mark_compound(mod, head, text, start_marker, end_marker, window=400):
    """Wrap the compound in markers and keep `window` characters on each side of it."""
    span = find_compound(mod, head, text)
    if span is None:  # unseen spelling: mark the dictionary form in front of the sentence
        return f"{start_marker} {mod} {head} {end_marker} {text[:2 * window]}"
    s, e = span
    left, right = text[max(0, s - window):s], text[e:e + window]
    return f"{left}{start_marker} {text[s:e]} {end_marker}{right}"
