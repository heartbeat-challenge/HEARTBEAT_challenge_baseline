# Copyright 2026 HEARTBEAT contributors.
# Licensed under the Apache License, Version 2.0.
"""Recognize a single asserted event count in an English or Chinese Audio answer."""

import re
import unicodedata
from typing import Optional


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_ORDINALS = "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_TENS_ORDINAL = "twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth".split()
_WORD_VALUES = {word: n for group in (_ONES, _ORDINALS) for n, word in enumerate(group)}
_WORD_VALUES.update({word: 10 * n for group in (_TENS, _TENS_ORDINAL) for n, word in enumerate(group, 2)})
_WORD_VALUES.update(once=1, twice=2, thrice=3, single=1, none=0)


def _alternatives(words):
    return "(?:" + "|".join(words) + ")"


_UNIT_WORD = _alternatives(_ONES[1:10])
_SMALL_NUMBER = _alternatives([
    _alternatives(_TENS) + "(?:[ -]" + _alternatives(_ONES[1:10] + _ORDINALS[1:10]) + ")?",
    *_TENS_ORDINAL, *_ONES, *_ORDINALS,
])
_EN_NUMBER = (
    r"(?<![a-z0-9_])(?:" + _UNIT_WORD + r" hundred(?:th|(?: and)? " + _SMALL_NUMBER + r")?|"
    + _SMALL_NUMBER + r"|once|twice|thrice|single|none)(?![a-z0-9_])"
)
_ZH_DIGITS = "零一二三四五六七八九"
_ZH_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_ZH_NUMBER = r"第?[" + _ZH_DIGITS + "".join(_ZH_UNITS) + r"]+"
_DIGITS = r"(?<![a-z0-9_])(?:第\s*)?[0-9]+(?:st|nd|rd|th)?(?![a-z0-9_])"
_NUMBER = re.compile(f"(?:{_DIGITS}|{_EN_NUMBER}|{_ZH_NUMBER})")

# Strip complete measurements, including their units, before finding event counts.
# In particular, the word "second" in "one second" is a unit of time.
_MEASURE = re.compile(
    r"(?:(?<![a-z0-9_])(?:[0-9]+(?:\.[0-9]+)?)|" + _EN_NUMBER + "|" + _ZH_NUMBER + ")"
    r"\s*(?:milliseconds?|msecs?|ms|seconds?|secs?|s|minutes?|mins?|hours?|years?|hz|khz|bpm|db|%|percent|"
    r"dollars?|degrees?)(?![a-z])|(?:(?<![a-z0-9_])\d+|" + _alternatives(_ONES) + r")-second\b|"
    r"\ba second(?=\s*([.,;!]|$)| (?:later|ago|to|of)\b)|"
    r"(?:[0-9]+(?:\.[0-9]+)?|[" + _ZH_DIGITS + "".join(_ZH_UNITS) + r"]+)\s*"
    r"(?:毫秒|秒(?:钟)?|分钟|小时|赫兹|分贝|度|元|年)|"
    r"(?<!\w)\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?!\d)"
)
_UNCERTAIN = re.compile(
    r"[?？]|\b(?:or|either|between|if|unless|maybe|perhaps|probably|possibly|approximately|"
    r"nearly|almost|roughly|not|never|no|cannot|minus|negative|per|"
    r"could|would|might|will|should|uncertain|unsure|least|most)\b|n['’]t\b|"
    r"不|没|未|或|还是|可能|也许|如果|假如|大约|大概|至少|至多|超过|不到|负"
)
_INVALID_NUMERIC = re.compile(
    r"[0-9][.,/][0-9]|(?:^|[\s:=])[-−+]\s*[0-9]|[0-9]\s*[-–—~至到]\s*[0-9]|"
    r"\b(?:thousand|million|billion|point|half|quarter|fewer than|more than|less than)\b"
)
_EN_PREFIX = re.compile(
    r"(?:\b(?:count|total|tally|answer)(?: (?:is|was|of|to|at|stands at|has reached|increased to|now))*|"
    r"\b(?:number|count|total) of [a-z -]+? (?:is|was|to)|"
    r"\b(?:heard|hear|counted|detected|identified|noticed|makes(?: it)?|marks|reached)|"
    r"\b(?:beep|event|occurrence|time|ring|chime|click|knock|hit|speaker) (?:number|#)|"
    r"\b(?:there (?:are|were|have been)|that['’]s|(?:this|that|it) (?:is|was))"
    r")(?: (?:exactly|only|now|the|a|number))*\s*[:=#]?\s*$"
)
_ZH_PREFIX = re.compile(
    r"(?:计数|数目|数量|次数|总数|总计|合计|累计|共|听到|听见|数到|检测到|出现|响|是|为|达到)"
    r"(?:已经|一共|总共|共有|共|有|为|是|到|了|第|:|\s)*$"
)
_ZH_CLASSIFIER = re.compile(r"\s*(?:次|遍|声|个|位|人|下|种|段|名|回|起|件|组|轮|句|首|拍|响)")
_EN_EVENT = re.compile(
    r"\s+(?:times?|occurrences?|events?|instances?|beeps?|bleeps?|sounds?|tones?|clicks?|"
    r"knocks?|rings?|chimes?|hits?|beats?|claps?|speakers?|voices?|mentions?|in total|so far)\b"
)
_ORDINAL_WORDS = set(_ORDINALS + _TENS_ORDINAL)
_TRADITIONAL = str.maketrans(
    "〇两兩萬聲個種組輪響聽見現計數總共為達這沒還許後負鐘時點約過幾確應該壹貳贰參叁肆伍陸陆柒捌玖拾佰仟",
    "零二二万声个种组轮响听见现计数总共为达这没还许后负钟时点约过几确应该一二二三三四五六六七八九十百千",
)


def _integer(token):
    token = token.strip().removeprefix("第").strip()
    if token[0].isascii() and token[0].isdigit():
        digits = token.rstrip("stndrh")
        try:
            number = int(digits)
        except ValueError:
            return None
        suffix = token[len(digits):]
        expected = "th" if 11 <= number % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
        return number if not suffix or suffix == expected else None
    if token[0].isascii():
        value = 0
        for word in token.replace("-", " ").split():
            if word.startswith("hundred"):
                value *= 100
            elif word != "and":
                value += _WORD_VALUES[word]
        return value

    # Chinese cardinals use descending powers within each group of ten thousand.
    total = group = 0
    digit = None
    previous_unit = 10000
    for char in token:
        if char in _ZH_DIGITS:
            if digit not in (None, 0):
                return None  # 两三次 gives alternatives, not a positional numeral.
            digit = _ZH_DIGITS.index(char)
        elif char == "万":
            if total or not (group or digit):
                return None
            total = (group + (digit or 0)) * 10000
            group, digit, previous_unit = 0, None, 10000
        else:
            unit = _ZH_UNITS[char]
            if unit >= previous_unit or digit == 0 or (digit is None and unit != 10):
                return None
            group += (digit or 1) * unit
            digit, previous_unit = None, unit
    return total + group + (digit or 0)


def _is_ordinal(token):
    last_word = token.replace("-", " ").split()[-1]
    return (token.startswith("第") or last_word in _ORDINAL_WORDS or last_word == "hundredth"
            or re.fullmatch(r"[0-9]+(?:st|nd|rd|th)", token) is not None)


def parse_count_answer(text: str) -> Optional[int]:
    """Return the unique asserted nonnegative count, or None for an unclear answer."""
    if not isinstance(text, str):
        return None
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split()).translate(_TRADITIONAL)
    text = re.sub(r"(?<=[\u3400-\u9fff0-9]) (?=[\u3400-\u9fff])|(?<=[\u3400-\u9fff]) (?=[0-9])", "", text)
    if not text or re.search(r"[{}\[\]`]", text):
        return None
    # A quoted expression may be the word being counted ("second", "not", etc.).
    text = re.sub(r""""[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)'[^']*'(?!\w)|「[^」]*」""", " <quote> ", text)
    text = text.replace("一共", "共").replace("不同", "各异")
    text = re.sub(r"\b(" + "|".join(_TENS) + r") second\b", r"\1-second", text)
    text = _MEASURE.sub(" <unit> ", text)
    if _UNCERTAIN.search(text) or _INVALID_NUMERIC.search(text):
        return None
    matches = list(_NUMBER.finditer(text))
    values = set()
    for index, match in enumerate(matches):
        token = match.group().strip()
        before, after = text[:match.start()], text[match.end():]
        if index:
            previous = matches[index - 1]
            gap = text[previous.end():match.start()].strip()
            if not gap and token == "one" and _is_ordinal(previous.group()):
                continue  # "the third one"
            if gap in ("", "to", "through", "-", "–", "—", "~", "/", "至", "到", "或"):
                return None
        if (re.match(r"\s+(?:more|additional|new)\b", after)
                or re.search(r"(?:又(?:听到|出现|响)?了?|新增|增加了?)\s*$", before)):
            continue  # An increment alone does not specify the running total.
        if re.match(r"\s*(?:thousands?|millions?|hundreds?|[点半多几])", after) or re.search(
            r"(?:\b(?:around|about|over|under)|[-−+])\s*$", before
        ):
            return None
        if re.match(r"\s*(?:<unit>|(?:half|minute|hour|mark|place|floor|chapter|page|channel|of the|in a while)\b)", after):
            continue
        clause_start = not before.strip() or re.search(r"[,!;.(]\s*(?:the |a )?$", before)
        named_ordinal = _is_ordinal(token) and (
            clause_start or re.search(r"\b(?:the|a|my|our|its)\s+$", before) or token.startswith("第"))
        if not (clause_start or named_ordinal or _EN_PREFIX.search(before) or _ZH_PREFIX.search(before)
                or _ZH_CLASSIFIER.match(after) or _EN_EVENT.match(after) or token in ("once", "twice", "thrice")):
            continue
        value = _integer(token)
        if value is None:
            return None
        values.add(value)
    return values.pop() if len(values) == 1 else None
