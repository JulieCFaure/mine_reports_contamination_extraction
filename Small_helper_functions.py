import os, hashlib, json, ast

def dedupe_docs(docs):
    """Exact-text dedupe within each PDF (keeps first occurrence)."""
    seen = set()
    out = []
    for d in docs:
        pdf = os.path.basename(d.metadata.get("source", "unknown.pdf"))
        text_norm = " ".join((d.page_content or "").split())
        h = hashlib.md5(text_norm.encode("utf-8")).hexdigest()
        key = (pdf, h)
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def loads_array_robust(s, default=None):
    """Parse the outermost [...] array from model output. Returns a Python list."""
    if default is None:
        default = []
    if s is None:
        return default

    s = str(s).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end == -1 or end < start:
        return default

    arr = s[start:end+1]
    try:
        x = json.loads(arr)
        return x if isinstance(x, list) else default
    except Exception:
        try:
            x = ast.literal_eval(arr)
            return x if isinstance(x, list) else default
        except Exception:
            return default
