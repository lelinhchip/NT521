"""Display helpers only. The original APPT inputs and scores stay untouched."""
import re
from difflib import SequenceMatcher
from html import escape
from os.path import commonprefix

# Preserve this order for the selector and the previous/next buttons.
LARGE_CASES = {
    "large-09727": "A · Kiểm tra khoảng giá trị",
    "large-04558": "B · Kiểm tra ReadListener",
    "large-01203": "C · Giá trị trả về",
    "large-02075": "D · Danh sách lớp đã import",
    "large-05918": "E · Kết quả sau nhánh điều kiện",
}
LARGE_BRIEFS = {
    "large-09727": ("if (r.contains(k)) return true;", "if (true) return true;"),
    "large-04558": ("return coyoteRequest.getReadListener() != null;",
                    "return coyoteRequest.getReadListener() == null;"),
    "large-01203": ("return false;", "return true;"),
    "large-02075": ("if (importedClassIndex.isEmpty())", "if (!importedClassIndex.isEmpty())"),
    "large-05918": ("return true;", "return false;"),
}
LARGE_NOTES = {
    "large-09727": "Khi ranges có phần tử, bản vá trả về true ngay ở vòng lặp đầu, kể cả khi k nằm ngoài mọi khoảng.",
    "large-04558": "isBlocking() đổi sang trả về true khi getReadListener() trả về null. Hãy thử cả hai trạng thái của listener.",
    "large-01203": "Nhánh cuối đổi từ false sang true. Hãy kiểm tra đường đi nào trong hàm dẫn đến lệnh return này.",
    "large-02075": "Dấu ! khiến chương trình chỉ thêm ký tự xuống dòng khi importedClassIndex có phần tử.",
    "large-05918": "Cả hai lệnh return trong đoạn trích sau vá đều trả về false. Hãy thử đầu vào từng dẫn đến kết quả true.",
}

# Match Java operators as a unit and preserve all whitespace in the original code.
TOKEN = re.compile(r"\s+|[\w$]+|>>>=?|>>=?|<<=?|&&|\|\||\+\+|--|->|::|[=!<>+\-*/%&|^]=|.")


def highlighted_pair(before, after):
    """Return display-only markup. Never pass highlighted code to the models."""
    old, new = TOKEN.findall(before), TOKEN.findall(after)
    # Anchor equal ends first, including nested parentheses around a changed expression.
    prefix = commonprefix((old, new))
    old, new = old[len(prefix):], new[len(prefix):]
    suffix = commonprefix((old[::-1], new[::-1]))[::-1]
    if suffix:
        old, new = old[:-len(suffix)], new[:-len(suffix)]
    start = escape("".join(prefix))
    left, right = [start], [start]

    def render(tokens, side, changed):
        text = escape("".join(tokens))
        if not changed or not text:
            return text
        return f'<mark class="{side}">{text}</mark>'

    # Keep punctuation in short edits. Limit matching of repeated tokens in long inputs.
    diff = SequenceMatcher(None, old, new, autojunk=max(len(old), len(new)) > 1200)
    for tag, a, b, c, d in diff.get_opcodes():
        left.append(render(old[a:b], "removed", tag != "equal"))
        right.append(render(new[c:d], "added", tag != "equal"))
    end = escape("".join(suffix))
    return "".join(left) + end, "".join(right) + end


def compact_pair(before, after, *, large=False):
    """Choose a bounded window with shared context around the first edit."""
    limit = 112
    old, new = before, after
    if large:
        # Many Large rows contain opposing diff prefixes followed by indentation.
        # Skip that first pair only when a real edit follows in the snippets.
        i = len(commonprefix((old, new)))
        if (re.match(r"-(?:\t| {2,})", old[i:]) and re.match(r"\+(?:\t| {2,})", new[i:])
                and old[i+1:].split() != new[i+1:].split()):
            old, new = old[i+1:], new[i+1:]

    old, new = " ".join(old.split()), " ".join(new.split())
    if old == new:
        if before == after:
            stop = old.rfind(" ", 70, limit)
            snippet = old if len(old) <= limit else old[:stop if stop >= 0 else limit] + " …"
            return snippet, snippet
        # Keep a whitespace-only change visible.
        old, new = (v.replace(" ", "·").replace("\t", "⇥").replace("\n", "↵") for v in (before, after))

    prefix = commonprefix((old, new))
    pos = len(prefix)
    if pos > 42:
        start = prefix.find(" ", len(prefix)-42)
        prefix = "… " + prefix[start+1:] if start >= 0 else "…" + prefix[-42:]
    left, right = old[pos:], new[pos:]
    # Only show a bounded region when there are several distinct edits. Align
    # the end at a shared run of tokens, avoiding a false edit at the cut.
    if max(len(left), len(right)) > limit - len(prefix):
        a, b = TOKEN.findall(left[:240]), TOKEN.findall(right[:240])
        for i, j, size in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
            context = "".join(a[i:i+size]).split("//", 1)[0]
            if len(context.strip()) < 6:
                continue
            mid1, mid2 = "".join(a[:i]), "".join(b[:j])
            free = limit - len(prefix) - max(len(mid1), len(mid2))
            if free >= 6:
                tail = context[:min(free, 42)].rstrip() + " …"
                return prefix + mid1 + tail, prefix + mid2 + tail
            break
    suffix = commonprefix((left[::-1], right[::-1]))[::-1]
    if suffix:
        left, right = left[:-len(suffix)], right[:-len(suffix)]
    space = limit - len(prefix)
    # Clip common context equally so truncation cannot invent a second edit.
    room = max(0, space - max(len(left), len(right)))
    tail = suffix if len(suffix) <= room else suffix[:room] + " …"

    def window(middle):
        if len(middle) > space:
            return prefix + middle[:space] + " …"
        return prefix + middle + tail

    return window(left), window(right)
