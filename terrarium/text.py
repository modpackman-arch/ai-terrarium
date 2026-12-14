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


# Only index explicit, single-valued statements. Do not label arbitrary prose
# as fact, infer a speaker's motives or consult hidden world state.
PAIR = r"[\[(]\s*(-?\d{1,6})\s*,\s*(-?\d{1,6})\s*[\])]"
LAND = r"(meadow|woodland|marsh|ridge)"
TERRAIN = re.compile(rf"(?:terrain\s+(?:at\s+)?)?{PAIR}\s*(?:=|:|is\s+)\s*{LAND}", re.I)
AT_TILE = re.compile(rf"{LAND}\s+at\s+{PAIR}", re.I)
STATEMENT = re.compile(r"([\w][\w '’-]{0,63}?)\s*(?:=|\s+is\s+)\s*([^=?!.;\n]{1,96})", re.I)


def terrain_topic(location):
    return f"terrain ({location[0]}, {location[1]})"


def visible_prose(message, page):
    """Keep complete lines in the fitted preview and any matching text page."""
    text = message.get("text", "")
    if message.get("truncated"):
        text = text.rpartition("\n")[0] + "\n"
    ref = message.get("ref") or message.get("text_ref")
    if ref and page.get("ref") == ref:
        fragment = page["text"]
        if page.get("page", 1) > 1:
            fragment = fragment.partition("\n")[2]
        if page.get("page") != page.get("pages"):
            fragment = fragment.rpartition("\n")[0]
        text += "\n" + fragment
    return text


def statements(text):
    """Read up to eight lines of explicit claims, one per line."""
    for line in text.split("\n", 8)[:8]:
        line = " ".join(line.split()).removesuffix(".")
        if not line or len(line) > 180:
            continue
        if match := TERRAIN.fullmatch(line):
            x, y, value = match.groups()
        elif match := AT_TILE.fullmatch(line):
            value, x, y = match.groups()
        else:
            match = STATEMENT.fullmatch(line)
            if match:
                topic, value = match.groups()
                if value.strip():
                    yield topic.strip().casefold(), value.strip(), line
            continue
        yield terrain_topic([int(x), int(y)]), value.casefold(), line
