import re

FREE_TEXT = "any nonblank text"
PAGE_NUMBER = "positive page number as a string"
PAGE_PATTERN = r"^[1-9][0-9]{0,8}$"
PAGE_SIZE = 160
PREVIEW_CHARS = 512


def preview(item, limit=PREVIEW_CHARS):
    text = item["text"]
    if len(text) <= limit:
        return item
    return {**item, "text": text[:limit], "truncated": True}


def page_count(text):
    return (len(text) + PAGE_SIZE - 1) // PAGE_SIZE


def page_text(text, page):
    offset = (page - 1) * PAGE_SIZE
    return text[offset:offset + PAGE_SIZE]


def valid_page(value):
    return re.fullmatch(PAGE_PATTERN, value) is not None
