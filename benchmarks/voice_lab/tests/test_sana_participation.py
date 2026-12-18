from benchmarks.voice_lab.sana_participation import score_reply


def result(start, duration, text, *, final=True, endpoint=False):
    return {"type": "Results", "ms": (start + duration) * 1000 + 200, "start": start, "duration": duration,
            "is_final": final, "speech_final": endpoint, "channel": {"alternatives": [{"transcript": text}]}}


def test_replay_reports_raw_and_assembled_text_and_stops_at_the_first_complete_endpoint():
    first = result(1.2, .2, "Yes,")
    rows = [result(.2, .4, "Speaking."), first, first, result(1.4, .6, "I can talk. Thank you.", endpoint=True),
            result(2.2, .5, "Later context.", endpoint=True)]
    baseline = lambda text: "yes" if text == "Yes, I can talk." else "unclear"
    revised = lambda text: baseline(text.removesuffix(" Thank you."))
    output = score_reply(rows, 1000, baseline, revised)
    assert output["excluded_before_prompt"] == ["Speaking."]
    assert output["evaluated_text"] == "Yes, I can talk. Thank you."
    assert output["raw_final_text"] == "Yes, I can talk. Thank you. Later context."
    assert (output["before"], output["after"]) == ("unclear", "yes")


def test_replay_keeps_unresolved_interim_and_missing_endpoint_unclassified():
    rows = [result(1.2, .5, "Yes,"), result(1.8, .7, "if I can finish this first", final=False)]
    classify = lambda _: "yes"
    output = score_reply(rows, 1000, classify, classify)
    assert output["raw_final_text"] == "Yes,"
    assert output["native_endpoint_ms"] is None
    assert output["before"] is output["after"] is None
