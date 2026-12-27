"""The short text about tomorrow on the website: what to say, a version written by code, and a check of any other.

Code always decides what stands out about the day, such as a holiday or a jump from last week, and
does every calculation. `by_code` puts that into plain sentences. `prompt` asks a language model to
write around the same facts instead (wnyload/ai_summary.py), and `problems` then compares what it
wrote with the facts. Text with any problem is never shown.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import pandas as pd

from . import config
from .features import special_day

# How big something must be to be worth a mention
JUMP_PCT = 7  # the peak against the same weekday last week
CLOSE_PCT = 3  # and how near it is to count as close
JUMP_F = 10  # the high temperature, likewise
GAP_PCT = 3  # our peak against NYISO's
BIG_ERROR_PCT, ERROR_GAP = 5, 2.5  # our average error on the last finished day, and how far it is from NYISO's
STREAKS = {60: 2.5, 30: 1.8, 14: 1.2}  # highest or lowest peak in this many days, and how unusual that is


def _whole(value: float) -> int:
    return int(round(float(value)))


def _hour_range(hour: int) -> str:
    """17 -> "5 to 6 PM" and 11 -> "11 AM to 12 PM"."""
    def name(h: int) -> str:
        return f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"
    start, end = name(hour), name((hour + 1) % 24)
    return f"{start[:-3] if start[-2:] == end[-2:] else start} to {end}"


def _daily_peaks(load: pd.Series, before: date) -> pd.Series:
    """The highest hour of each complete day before a date."""
    load = load[load.index >= pd.Timestamp(before - timedelta(days=100)).tz_localize(config.LOCAL_TZ)].dropna()
    days = load.groupby(load.index.tz_convert(config.LOCAL_TZ).date)
    peaks = days.max()[days.count() >= 23]  # 23 when the clocks go forward
    return peaks[peaks.index < before]


def facts(day: date, forecast: pd.Series, temperature_f: pd.Series, nyiso: pd.Series, load: pd.Series,
          high_last_week_f: float | None = None, last_errors: tuple[date, float, float] | None = None) -> dict:
    """Everything the text may say about `day`, with each comparison worked out, direction included.

    The three forecasts are hourly for that day, and `load` is the actual load so far. `last_errors`
    is the last finished day with our average error on it and NYISO's, in percent.
    """
    at = forecast.idxmax().tz_convert(config.LOCAL_TZ)
    peak, high = _whole(forecast.max()), _whole(temperature_f.max())
    weekday = f"{day:%A}"
    peaks = _daily_peaks(load, day - timedelta(days=1))  # nothing from the day the forecast is made
    notes = []  # (how unusual, the phrase, {number: "higher" or "lower"})

    def way(a: float, b: float) -> str:
        return "higher" if a > b else "lower"

    week_ago = day - timedelta(days=7)
    last_week = _whole(peaks[week_ago]) if week_ago in peaks.index else None
    if last_week and (gap := abs(peak - last_week)) / peak * 100 >= JUMP_PCT:
        notes.append((gap / peak * 100 / JUMP_PCT, f"The peak is {gap:,} MW {way(peak, last_week)} than last {weekday}'s "
                      f"actual peak of {last_week:,} MW", {gap: way(peak, last_week)}))
    if high_last_week_f is not None and (gap := abs(high - _whole(high_last_week_f))) >= JUMP_F:
        warmer = high > high_last_week_f
        notes.append((gap / JUMP_F, f"The high temperature is {gap}°F {'warmer' if warmer else 'cooler'} than last {weekday}'s",
                      {gap: "higher" if warmer else "lower"}))
    for n, unusual in STREAKS.items():
        recent = peaks.iloc[-n:]
        if len(recent) == n and not recent.min() <= peak <= recent.max():
            direction = way(peak, recent.max())
            notes.append((unusual, f"The peak is {direction} than on any of the last {n} finished days", {n: direction}))
            break
    if nyiso.notna().all():
        theirs = _whole(nyiso.max())
        if (gap := abs(peak - theirs)) / peak * 100 >= GAP_PCT:
            notes.append((gap / peak * 100 / GAP_PCT, f"The peak is {gap:,} MW {way(peak, theirs)} than the {theirs:,} MW "
                          "forecast by NYISO, the grid operator", {gap: way(peak, theirs)}))
    errors = None
    if last_errors and timedelta(0) < day - last_errors[0] < timedelta(days=7):  # so that its weekday is clear
        ours, theirs = (round(float(e), 1) for e in last_errors[1:])
        if ours >= BIG_ERROR_PCT or abs(ours - theirs) >= ERROR_GAP:
            errors = [ours, theirs]
            notes.append((max(ours / BIG_ERROR_PCT, abs(ours - theirs) / ERROR_GAP),
                          f"On {last_errors[0]:%A}, the last finished day, our forecast was off by {ours}% on average "
                          f"and NYISO's by {theirs}%", {}))
    notes = sorted(notes, key=lambda n: -n[0])[:2]
    if not notes and last_week:  # an ordinary day
        gap = abs(peak - last_week)
        close = gap / peak * 100 < CLOSE_PCT
        notes = [(0, f"The peak is {'close to' if close else f'{gap:,} MW {way(peak, last_week)} than'} last {weekday}'s "
                  f"actual peak of {last_week:,} MW", {} if close else {gap: way(peak, last_week)})]

    holiday = special_day(day)
    if holiday and holiday.startswith("Between"):  # a stretch of quiet days, not a holiday
        holiday = None
    return {
        "date": str(day), "day": f"{weekday}, {day:%B} {day.day}",
        "holiday": holiday and holiday.replace("Day after", "the day after").replace("; ", " and "),
        "peak_mw": peak, "peak_time": _hour_range(at.hour), "low_f": _whole(temperature_f.min()), "high_f": high,
        "notes": [text for _, text, _ in notes],
        "directions": [[number, direction] for _, _, found in notes for number, direction in found.items()],
        "errors": errors,
    }


def by_code(x: dict) -> str:
    sentences = [f"{x['day']} is {x['holiday']}"] if x["holiday"] else []
    sentences.append(f"Demand should peak at {x['peak_mw']:,} MW from {x['peak_time']}{'' if x['holiday'] else ' on ' + x['day']}, "
                     f"with temperatures from {x['low_f']}°F to {x['high_f']}°F")
    return " ".join(f"{s}." for s in [*sentences, *x["notes"]])


RULES = """You write the short daily summary on a web page that forecasts electricity demand in the Buffalo, New York area. Your readers are ordinary, curious people.

Write 2 or 3 sentences, 55 words at most. Open with what makes this day different, then work in the rest, the way a good local reporter would. If a holiday is given, name it early.

You must include: the weekday and date, the peak in MW and its time, the high temperature, and the first point under "What stands out".
Use the other points only if they fit.

Rules:
- Copy numbers and times exactly as written. Never calculate, round or add a number, and never write a number as a word.
- Name a holiday only if it is given below, exactly as it is given.
- This is a forecast, so write "should" or "is forecast to", not that it will happen.
- Two facts may stand side by side, but do not say that one causes the other.
- No advice, guesses, drama or praise. No exclamation marks, headings or lists. Do not write "today" or "tomorrow".
- Do not open with "It is" or "Our forecast". Join facts into flowing sentences instead of listing them one by one.
Reply with the summary only."""


def prompt(x: dict) -> str:
    return (f"{RULES}\n\nDay: {x['day']}\nHoliday: {x['holiday'] or 'none'}"
            f"\nForecast peak: {x['peak_mw']:,} MW, from {x['peak_time']}"
            f"\nTemperatures: low {x['low_f']}°F, high {x['high_f']}°F"
            "\n\nWhat stands out:\n" + ("\n".join(f"{i}. {n}" for i, n in enumerate(x["notes"], 1)) or "Nothing special."))


NUMBER = re.compile(r"(?<![\w.,])-?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?")
NUMBER_WORDS = re.compile(r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|fifteen|twenty|thirty|forty|fifty|sixty|"
                          r"hundred|thousand|half|third|quarter|double|triple|twice|minus|below zero)\b", re.I)
HIGHER = r"higher|above|more|up|over|exceed\w*|greater|increase\w*|rise\w*|warmer|hotter|larger|highest"
LOWER = r"lower|below|less|down|under|fewer|smaller|decrease\w*|drop\w*|fall\w*|cooler|colder|lowest"
DIRECTION = re.compile(rf"\b(?:({HIGHER})|({LOWER}))\b", re.I)
CLAIMS = re.compile(r"\b(because|due to|driven|driving|caus\w+|thanks to|as a result|push\w*|fuel\w*|boost\w*|lead\w* to|"
                    r"consider|conserve|please|record|likely|probably|expect to see)\b", re.I)
RELATIVE_DAYS = re.compile(r"\b(today|tonight|tomorrow|yesterday)\b", re.I)  # wrong by the time some people read it
NAMED_DAYS = re.compile(r"\b((?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day|January|February|March|April|May|June|July|August|September|"
                        r"October|November|December)")
HOLIDAYS = re.compile(
    r"\b(christmas(?: day| eve)?|xmas|boxing day|new year(?:'?s)?(?: day| eve)?|(?:the day after )?thanksgiving|black friday|"
    r"independence day|(?:the )?fourth of july|easter(?: sunday| monday)?|good friday|holy \w+|memorial day|labor day|juneteenth|"
    r"columbus day|indigenous peoples\W* day|veterans\W* day|presidents\W* day|(?:washington|lincoln)'?s birthday|"
    r"martin luther king|mlk|election day|halloween|valentine\w*|st\.? patrick\w*|mother's day|father's day|hanukkah|"
    r"super bowl|holidays?)\b", re.I)
ODD = re.compile(r"[*#!<>{}\[\]\\|`]|https?:|www\.|^\s*-", re.M)


def _plain(text: str) -> str:
    return text.replace("’", "'").replace("−", "-").replace("\u202f", " ").replace("\u00a0", " ")


def problems(text: str, x: dict) -> list[str]:
    """Reasons not to show a text. It is held to the facts strictly, so a few true ones fail too."""
    text = _plain(text)
    given = _plain(" ".join([x["day"], x["holiday"] or "", f"{x['peak_mw']} {x['peak_time']} {x['low_f']} {x['high_f']}", *x["notes"]]))
    found = []

    def numbers(s: str) -> list[float]:
        return [float(n.replace(",", "")) for n in NUMBER.findall(s)]

    said = set(numbers(text))
    if extra := said - set(numbers(given)):
        found.append(f"numbers not in the facts: {sorted(extra)}")
    if m := NUMBER_WORDS.search(text):
        found.append(f"number in words: {m[0]}")
    if not {x["peak_mw"], x["high_f"]} <= said:
        found.append("peak or high temperature missing")
    if x["notes"] and (main := set(numbers(x["notes"][0]))) and not main & said:
        found.append("main point missing")

    def squash(s: str) -> str:
        return re.sub(r"[\s.,]", "", re.sub(r"\band\b|–", "to", s.lower()))

    if squash(x["peak_time"]) not in squash(text):
        found.append("peak time missing or worded differently")

    # Days and holidays: the right ones named, and no others
    if other := {d for d in NAMED_DAYS.findall(text) if d not in given}:
        found.append(f"days not in the facts: {sorted(other)}")
    if m := RELATIVE_DAYS.search(text):
        found.append(f"will be out of date: {m[0]}")
    holiday = _plain(x["holiday"] or "").lower()
    core = holiday.split(" (")[0].removesuffix(" day")
    if core and core not in text.lower():
        found.append("holiday not named")
    if not core and x["day"].split(", ")[1].lower() not in text.lower():  # a holiday's name says enough
        found.append("date missing")
    for m in HOLIDAYS.finditer(text):
        name = m[0].lower()
        if name not in holiday and not (holiday and name == "holiday"):
            found.append(f"holiday not in the facts: {m[0]}")

    # Each difference has to go the right way
    sentences = re.split(r"(?<=[.!?])\s+", text)
    truth: dict[int, set] = {}
    for n, direction in x["directions"]:
        truth.setdefault(n, set()).add(direction)
    for sentence in sentences:
        for n, directions in truth.items():
            if not (m := re.search(rf"(?<![\d,.])(?:{n:,}|{n})(?![\d,]*\d)", sentence)):
                continue
            near = DIRECTION.search(sentence[m.end():m.end() + 30]) or ([*DIRECTION.finditer(sentence[:m.start()])] or [None])[-1]
            if near and ("higher" if near[1] else "lower") not in directions:
                found.append(f"direction may be wrong: {near[0]} at {n}")
    if x["errors"] and x["errors"][0] != x["errors"][1]:
        ours, theirs = map(str, x["errors"])
        names = {ours: "A", theirs: "B", "NYISO": "b"}
        mention = re.compile(rf"\b[Oo]ur\b|NYISO|(?<![\d.])(?:{re.escape(ours)}|{re.escape(theirs)})(?![\d.]*\d)")
        for sentence in sentences:
            order = " ".join(names.get(w, "a") for w in mention.findall(sentence))
            if re.search("[AB]", order) and order not in ("a A b B", "a A B b", "b B a A", "b B A a", "a A"):
                found.append("unclear whose error is whose")

    if m := CLAIMS.search(text):
        found.append(f"cause, advice or guess: {m[0]}")
    count = len(re.findall(r"[.!?](?:\s|$)", text))
    if not 1 <= count <= 5 or len(text.split()) > 75:
        found.append(f"length: {count} sentences, {len(text.split())} words")
    if ODD.search(text):
        found.append("formatting")
    return found
