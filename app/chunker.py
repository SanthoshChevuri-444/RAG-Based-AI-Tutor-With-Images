"""Sentence-aware chunking with overlap. Keeps page + section."""
import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")

def _words(s):
    return len(s.split())

def chunk_pages(pages, target_words=140, overlap_words=30):
    chunks, section = [], "Introduction"
    buf = []        # list of (sentence, page)
    fresh = False   # True if buf has text not yet saved

    def flush():
        nonlocal buf, fresh
        if not fresh:
            return
        text = " ".join(s for s, _ in buf)
        if _words(text) >= 15:
            chunks.append({
                "id": f"c{len(chunks):03d}",
                "text": text,
                "pages": sorted({pg for _, pg in buf}),
                "section": section,
            })
        tail, n = [], 0  # carry the last sentences forward
        for s, pg in reversed(buf):
            tail.insert(0, (s, pg))
            n += _words(s)
            if n >= overlap_words:
                break
        buf, fresh = tail, False

    for p in pages:
        units, para = [], []
        for ln in p["text"].split("\n"):
            if HEAD.match(ln):
                if para:
                    units.append(("text", " ".join(para)))
                    para = []
                units.append(("head", ln))
            else:
                para.append(ln)
        if para:
            units.append(("text", " ".join(para)))

        for kind, u in units:
            if kind == "head":
                flush()
                buf, fresh, section = [], False, u
                continue
            for s in SENT.split(u):
                w = s.split()
                # split very long sentences into pieces
                for i in range(0, len(w), target_words):
                    buf.append((" ".join(w[i:i + target_words]), p["page"]))
                    fresh = True
                    if _words(" ".join(x for x, _ in buf)) >= target_words:
                        flush()
    flush()
    return chunks