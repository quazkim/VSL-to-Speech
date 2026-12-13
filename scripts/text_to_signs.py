"""Tách một câu tiếng Việt thành các từ có ký hiệu trong vocab (khớp dài nhất trước).

Chỉ khớp chính xác (kể cả dấu): khớp mờ sẽ nhầm "đâu" thành "đau", "bán" thành "bạn".
"""
import unicodedata

ALIASES = {"cám ơn": "cảm ơn", "cha": "bố", "má": "mẹ"}


def tokenize(text: str) -> list:
    text = unicodedata.normalize("NFC", text).lower().replace("_", " ")
    return "".join(c if c.isalnum() else " " for c in text).split()


def split_sentence(text: str, words: list) -> list:
    """Trả về [(từ trong vocab hoặc None, đoạn chữ gốc)]."""
    table = {tuple(tokenize(w)): w for w in words}
    for alias, word in ALIASES.items():
        if word in words:
            table.setdefault(tuple(tokenize(alias)), word)
    longest = max((len(k) for k in table), default=1)

    tokens, result, i = tokenize(text), [], 0
    while i < len(tokens):
        for n in range(min(longest, len(tokens) - i), 0, -1):
            key = tuple(tokens[i:i + n])
            if key in table:
                result.append((table[key], " ".join(key)))
                i += n
                break
        else:
            if result and result[-1][0] is None:  # gộp các chữ lạ liền nhau
                result[-1] = (None, result[-1][1] + " " + tokens[i])
            else:
                result.append((None, tokens[i]))
            i += 1
    return result
