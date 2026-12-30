"""The time and day in a caller's own words, in the many ways people say them."""

from datetime import date

import pytest

from app.voice.mira_wishes import read_wish

TODAY = date(2026, 12, 24)  # A Thursday.


def at(hour, minute=0):
    return hour * 60 + minute


def on(day):
    return date(2026, 12, day)


@pytest.mark.parametrize("text, times", [
    ("11:30 AM works for me", [(11, 30)]), ("So 11:30 AM is box for me.", [(11, 30)]), ("eleven thirty please", [(11, 30)]),
    ("half past eleven", [(11, 30)]), ("half eleven is okay", [(11, 30)]), ("quarter past ten", [(10, 15)]), ("quarter to ten", [(9, 45)]),
    ("11 30 is good", [(11, 30)]), ("at 11.30", [(11, 30)]), ("Book 9AM.", [(9, 0)]), ("nine o'clock", [(9, 0)]), ("9 o'clock please", [(9, 0)]),
    ("can I come at 5", [(17, 0)]), ("tomorrow at five", [(17, 0)]), ("5 in the evening", [(17, 0)]), ("around 12", [(12, 0)]),
    ("1 PM", [(13, 0)]), ("one thirty", [(13, 30)]), ("at noon", [(12, 0)]), ("11 or 11:30", [(11, 0), (11, 30)]),
    ("I don't want 11AM appointment. I asked you to book on 11:30AM.", [(11, 30)]), ("not 11, 11:30", [(11, 30)]), ("not 11 but 11:30", [(11, 30)]),
    ("I don't want 11 AM I want 11:30 AM", [(11, 30)]), ("11 AM, no sorry, 11:30 AM", [(11, 30)]), ("11 AM actually 11:30 AM", [(11, 30)]),
    ("Why did you say 11 AM? I said 11:30 AM", [(11, 30)]), ("you booked 11 AM, I want 11:30 AM", [(11, 30)]), ("11 AM is too early, 12:30 is good", [(12, 30)]),
    ("Move it from 9 AM to 9:30 AM", [(9, 30)]), ("I have an appointment at 9 AM, change it to 10 AM", [(10, 0)]), ("shift my appointment to 10:30", [(10, 30)]),
    ("But the 9AM and 09:30AM, it it's not work for me. So can you book me for the any other 11AM time?", [(11, 0)]),
    ("So only the 11:30AM slot is only available, or or is there any time it's also available?", []), ("Is there any slot at 11:30?", [(11, 30)]),
    ("11 AM, that's not possible", []), ("9 AM tomorrow is works for me", [(9, 0)]), ("make it 10 not 9", [(10, 0)]), ("anything but 11 AM", []),
    ("10 to 11 I am busy, 12:30 is fine", [(12, 30)]), ("I called at 9 AM and nobody answered", []), ("tomorrow or day after 10 AM", [(10, 0)]),
    ("The pain started at 9 AM", []), ("I have a fever for 3 days", []), ("my son is 11 years old", []), ("I have office till 5", []), ("in 2 weeks", []),
    ("on December 30", []), ("30th December", []), ("I have a meeting at 11 AM", []), ("two tablets", []), ("the first one", []), ("okay", []),
])
def test_times(text, times):
    assert read_wish(text, TODAY).times == tuple(at(*time) for time in times)


def test_the_whole_sentence_of_the_failed_call():
    wish = read_wish("Why couldn't you repeat it, say, 11AM? I asked you to book an appointment on 11:30AM. I don't want 11AM appointment.", TODAY)
    assert wish.times == (at(11, 30),) and wish.refused_times == {at(11)}
    wish = read_wish("I go with the Wednesday, December 13, like, 11:30AM. It's good for me.", TODAY)
    assert wish.days == {on(30)} and wish.times == (at(11, 30),)
    wish = read_wish("So, basically, tomorrow is not works for me. So I plan to visit next week, Monday, Thursday, in December on, like, "
                     "11:30 AM, Wednesday, 11:30AM, it works for me.", TODAY)
    assert wish.days == {on(28), on(30), on(31)} and wish.refused_days == {on(25)} and wish.times == (at(11, 30),)


@pytest.mark.parametrize("text, after, before", [
    ("anything after 11 AM", at(11), None), ("after 4 only", at(16), None), ("before 10 AM", None, at(10)), ("between 10 and 12", at(10), at(12)),
    ("from 2 to 4", at(14), at(16)), ("I can't come before 11", at(11), None), ("11 onwards", at(11), None), ("not after 1 PM", None, at(13)),
    ("11:30 AM or later", at(11, 30), None),
])
def test_ranges(text, after, before):
    wish = read_wish(text, TODAY)
    assert (wish.after, wish.before, wish.times) == (after, before, ())


@pytest.mark.parametrize("text, days, refused", [
    ("tomorrow", [25], []), ("day after tomorrow", [26], []), ("Wednesday", [30], []), ("Monday or Tuesday", [28, 29], []), ("on the 30th", [30], []),
    ("30 December", [30], []), ("December 30", [30], []), ("Wednesday 30 December", [30], []), ("not Monday, Tuesday", [29], [28]),
    ("I can't come on Monday", [], [28]), ("Monday is not possible, Wednesday is fine", [30], [28]), ("next week Monday", [28], []),
    ("I have fever since Monday", [], []), ("any day except Monday", [], [28]), ("tomorrow or day after", [25, 26], []), ("Tuesday not Monday", [29], [28]), ("Friday 26 December", [], []), ("tomorrow doesn't work", [], [25]), ("today evening", [24], []),
])
def test_days(text, days, refused):
    wish = read_wish(text, TODAY)
    assert wish.days == {on(day) for day in days} and wish.refused_days == {on(day) for day in refused}


@pytest.mark.parametrize("text, times, refused, after, before", [
    ("9AM and 09:30, and it's not work for me.", (), {540, 570}, None, None),
    ("9AM and 09:30 it's not work for me", (), {540, 570}, None, None),
    ("The nine to ten o'clock is not work for me.", (), {540, 570, 600}, None, None),
    ("So the doctor is not available after 10:00?", (), set(), 600, None),
    ("Isn't she free before 11 AM?", (), set(), None, 660),
    ("I'm not available after 10 AM", (), set(), None, 600),
    ("9 AM doesn't work, 11 AM please", (660,), {540}, None, None),
    ("9 or 9:30 AM is fine", (540, 570), set(), None, None),
])
def test_refused_times_of_the_call_at_14_40(text, times, refused, after, before):
    wish = read_wish(text, date(2026, 12, 24))
    assert (wish.times, set(wish.refused_times), wish.after, wish.before) == (times, refused, after, before)
