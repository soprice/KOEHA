import json
import threading
import time

import httpx

from koeha.core.events import Caption
from koeha.core.settings import Settings
from koeha.translation.prompt_profiles import subtitle_request_instruction
from koeha.translation.translator import (
    Translator,
    clean_translation,
    needs_language_retry,
    prepare_source_for_translation,
)


def test_final_translation_survives_api_failure_as_caption_error(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    output, errors = [], []
    translator = Translator(Settings(target="th", translation_model="test"), output.append, errors.append)
    translator.client.close()
    translator.client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    translator.submit(Caption(1, 0, 1, "こんにちは", True))
    translator.close()
    assert len(output) == 1 and output[0].text == "こんにちは"
    assert output[0].translation_error and errors


def test_slow_draft_cannot_replace_final(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    draft_started = threading.Event()
    release = threading.Event()
    output = []
    translator = Translator(Settings(target="th", translation_model="test"), output.append, list().append)
    translator.client.close()
    def respond(request):
        if threading.current_thread().name.startswith("koeha-draft"):
            draft_started.set()
            assert release.wait(2)
        return httpx.Response(200, json={"choices": [{"message": {"content": "สวัสดี"}}]})
    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    translator.submit(Caption(1, 0, 1, "こんにちは", False))
    assert draft_started.wait(2)
    translator.submit(Caption(1, 0, 2, "こんにちは。", True))
    release.set()
    translator.close()
    assert len(output) == 1 and output[0].final


def test_empty_preview_invalidates_inflight_draft_and_allows_same_text_again(monkeypatch):
    started, release = threading.Event(), threading.Event()
    output = []
    translator = Translator(Settings(target="th"), output.append, list().append, url_override="http://localhost")

    def translate(*_):
        started.set()
        assert release.wait(3)
        return "คำแปล"

    monkeypatch.setattr(translator, "_post_chat", translate)
    try:
        translator.submit(Caption(1, 0, 1, "speech", False))
        assert started.wait(3)
        translator.submit(Caption(1, 0, 2, "", False))
        release.set()
        translator.draft_future.result(timeout=3)
        assert not output

        translator.submit(Caption(1, 0, 3, "speech", False))
        translator.draft_future.result(timeout=3)
        assert [caption.end for caption in output] == [3]
        translator.submit(Caption(1, 0, 4, "", True))
        assert translator.last_committed == 1
        assert not translator.source_history
    finally:
        release.set()
        translator.close()


def test_close_cancels_unfinished_translations_in_order_after_grace(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    started = threading.Event()
    release = threading.Event()
    output = []
    translator = Translator(Settings(target="th", translation_model="test"), output.append, list().append)
    translator.client.close()
    def respond(request):
        started.set()
        release.wait(5)
        return httpx.Response(200, json={"choices": [{"message": {"content": "สวัสดี"}}]})
    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        for index in range(1, 6):
            translator.submit(Caption(index, 0, 1, "こんにちは", True))
        assert started.wait(5)
        first, _ = next(iter(translator.final_jobs.values()))
        began = time.monotonic()
        translator.close(grace=.2)
        assert time.monotonic() - began < 2
        assert not translator.client.is_closed
        translator.close(grace=0)
        assert [c.id for c in output] == [1, 2, 3, 4, 5]
        assert all("cancelled" in c.translation_error for c in output)
        release.set()
        first.result(timeout=3)
        assert [c.id for c in output] == [1, 2, 3, 4, 5]
    finally:
        release.set()
        if not translator.closed:
            translator.close(grace=0)


def test_live_style_switch_snapshots_requests(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    release = threading.Event()
    first_started = threading.Event()
    payloads = {}
    output, errors = [], []

    def respond(request):
        messages = json.loads(request.content)["messages"]
        dialogue = messages[-1]["content"]
        payloads[dialogue] = messages
        if dialogue == "first subtitle":
            first_started.set()
            assert release.wait(3)
        return httpx.Response(200, json={"choices": [{"message": {"content": "คำแปล"}}]})

    translator = Translator(Settings(target="th", translation_model="test"), output.append, errors.append)
    translator.client.close()
    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    old_style = translator.system_prompt
    try:
        translator.submit(Caption(1, 0, 1, "first subtitle", True))
        assert first_started.wait(3)
        translator.submit(Caption(2, 1, 2, "already submitted", True))
        translator.submit(Caption(3, 2, 3, "new request", True), system_prompt="New style")
    finally:
        release.set()
        translator.close()
    assert not errors and [caption.id for caption in output] == [1, 2, 3]
    instr = subtitle_request_instruction("th")
    # Caption 2 keeps the same style, so it receives Caption 1's verified Thai turn directly.
    assert payloads["already submitted"] == [
        {"role": "system", "content": old_style + "\n\n" + instr},
        {"role": "user", "content": "first subtitle"},
        {"role": "assistant", "content": "คำแปล"},
        {"role": "user", "content": "already submitted"},
    ]
    # Caption 3 switched styles: old-style Thai turns do not bias the new style, while source context stays available.
    new_req_key = next(k for k in payloads if k.endswith("new request"))
    assert payloads[new_req_key] == [
        {"role": "system", "content": "New style\n\n" + instr},
        {"role": "user", "content": "[Earlier context — do not translate]\nfirst subtitle\nalready submitted\n\n[Translate only this]\nnew request"},
    ]


def test_translator_tags_draft_vs_final_source_and_honors_live_draft_toggle(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    output = []
    translator = Translator(Settings(target="th", translation_model="test"), output.append, list().append)
    translator.client.close()
    translator.client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"choices": [{"message": {"content": "คำแปล"}}]})
        )
    )
    translator.submit(Caption(1, 0, 1, "プレビュー", False))
    translator.draft_future.result(timeout=2)
    translator.set_draft_enabled(False)
    translator.submit(Caption(2, 1, 2, "スキップ", False))
    assert translator.draft_future.done()
    translator.submit(Caption(1, 0, 2, "確定文", True))
    translator.close()

    assert len(output) == 2
    draft, final = output
    assert draft.translation_draft and draft.translated_source == "プレビュー"
    assert not final.translation_draft and final.translated_source == "確定文"


def test_reenabling_drafts_does_not_publish_a_request_invalidated_by_disabling(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    started, release = threading.Event(), threading.Event()
    output, errors = [], []
    translator = Translator(Settings(target="th", translation_model="test"), output.append, errors.append)
    translator.client.close()

    def respond(request):
        started.set()
        assert release.wait(3)
        return httpx.Response(200, json={"choices": [{"message": {"content": "translated"}}]})

    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        translator.submit(Caption(1, 0, 1, "old draft", False))
        assert started.wait(3)
        translator.set_draft_enabled(False)
        translator.set_draft_enabled(True)
        release.set()
        translator.draft_future.result(timeout=3)
        assert not output

        translator.submit(Caption(1, 0, 2, "fresh draft", False))
        translator.draft_future.result(timeout=3)
        assert len(output) == 1 and output[0].translated_source == "fresh draft"
        assert not errors
    finally:
        release.set()
        translator.close()


def test_preview_and_final_requests_use_only_recent_final_source_as_reference(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    preview_done = threading.Event()
    requests, errors = {}, []

    def on_caption(caption):
        if not caption.final:
            preview_done.set()

    replies = {
        "字幕1。": "คำแปลหนึ่ง",
        "字幕2。": "คำแปลสอง",
        "字幕3。": "คำแปลสาม",
        "字幕4。": "คำแปลสี่",
        "字幕5。": "คำแปลห้า",
        "次の": "ถัดไป",
        "次の字幕。": "คำแปลหก",
        "最後の字幕。": "คำแปลสุดท้าย",
    }

    def respond(request):
        messages = json.loads(request.content)["messages"]
        current = messages[-1]["content"]
        requests[current] = messages
        return httpx.Response(200, json={"choices": [{"message": {"content": replies[current]}}]})

    translator = Translator(Settings(target="th", translation_model="test"), on_caption, errors.append)
    translator.client.close()
    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        for id_ in range(1, 6):
            translator.submit(Caption(id_, id_ - 1, id_, f"字幕{id_}。", True))
        # Wait for the 5 finals to finish so their verified Thai pairs populate history before preview 6.
        translator.finals.submit(lambda: None).result(timeout=3)
        translator.submit(Caption(6, 5, 6, "次の", False))
        assert preview_done.wait(3)
        translator.submit(Caption(6, 5, 7, "次の字幕。", True))
        translator.submit(Caption(7, 7, 8, "最後の字幕。", True))
    finally:
        translator.close()

    assert not errors
    system = {"role": "system", "content": translator.system_prompt + "\n\n" + subtitle_request_instruction("th")}
    assert requests["字幕1。"] == [system, {"role": "user", "content": "字幕1。"}]
    recent_source = ["字幕2。", "字幕3。", "字幕4。", "字幕5。"]
    for subtitle, earlier in (
        ("次の", recent_source),
        ("次の字幕。", recent_source),
        ("最後の字幕。", recent_source[1:] + ["次の字幕。"]),
    ):
        expected = [system]
        for src in earlier:
            expected.append({"role": "user", "content": src})
            expected.append({"role": "assistant", "content": replies[src]})
        expected.append({"role": "user", "content": subtitle})
        assert requests[subtitle] == expected


def test_final_translations_preserve_order_and_context_under_variable_latency(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    emitted, errors = [], []
    payloads = {}
    translator = Translator(Settings(target="en", translation_model="test"), emitted.append, errors.append)
    translator.client.close()

    def respond(request):
        messages = json.loads(request.content)["messages"]
        user_text = messages[-1]["content"]
        payloads[user_text] = messages
        if user_text == "音声テストを開始します。":
            time.sleep(0.10)
            reply = "Starting the audio test."
        elif user_text == "音量レベルは正常です。":
            time.sleep(0.01)
            reply = "The volume level is normal."
        else:
            time.sleep(0.01)
            reply = "Continuing the recording."
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    translator.submit(Caption(1, 0.0, 1.5, "音声テストを開始します。", True))
    translator.submit(Caption(2, 1.6, 3.0, "音量レベルは正常です。", True))
    translator.submit(Caption(3, 3.1, 4.5, "このまま録音を続けます。", True))
    translator.close(grace=5.0)

    assert [c.id for c in emitted] == [1, 2, 3]
    assert not errors
    assert payloads["音量レベルは正常です。"][1:] == [
        {"role": "user", "content": "音声テストを開始します。"},
        {"role": "assistant", "content": "Starting the audio test."},
        {"role": "user", "content": "音量レベルは正常です。"},
    ]
    assert payloads["このまま録音を続けます。"][1:] == [
        {"role": "user", "content": "音声テストを開始します。"},
        {"role": "assistant", "content": "Starting the audio test."},
        {"role": "user", "content": "音量レベルは正常です。"},
        {"role": "assistant", "content": "The volume level is normal."},
        {"role": "user", "content": "このまま録音を続けます。"},
    ]


def test_endpoint_outage_does_not_stall_queue_and_throttles_duplicate_notices(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    emitted, errors = [], []
    translator = Translator(Settings(target="en", translation_model="test"), emitted.append, errors.append)
    translator.client.close()
    attempts = 0

    def respond(request):
        nonlocal attempts
        attempts += 1
        if attempts <= 5:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Service recovered."}}]})

    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    for idx in range(1, 7):
        translator.submit(Caption(idx, float(idx), float(idx + 1), f"line {idx}", True))
    translator.close(grace=5.0)

    assert len(emitted) == 6
    assert all(c.translation_error == "HTTP 503" for c in emitted[:5])
    assert emitted[5].translation == "Service recovered."
    assert len(errors) == 1


def test_clean_translation_strips_alien_script_glitches_for_thai():
    assert clean_translation("สวัสดีทุกคน ેણ ยินดีที่ได้พบกัน ધ 100%", "th") == "สวัสดีทุกคน ยินดีที่ได้พบกัน 100%"
    assert clean_translation("Hello ทุกคน! (2026)", "th") == "Hello ทุกคน! (2026)"
    assert clean_translation("こんにちは世界", "ja") == "こんにちは世界"
    # Strips thinking blocks, Japanese corner brackets, outer quotes, source echoes, and repeat loops.
    assert clean_translation("<think>internal note</think>\n「ข้อความตัวอย่าง」", "th") == "ข้อความตัวอย่าง"
    assert clean_translation("“สวัสดีทุกคน”", "th") == "สวัสดีทุกคน"
    assert clean_translation("こんにちは世界\nสวัสดีโลก", "th") == "สวัสดีโลก"
    assert clean_translation("คำซ้ำ คำซ้ำ คำซ้ำ คำซ้ำ คำซ้ำ", "th") == "คำซ้ำ คำซ้ำ"
    assert clean_translation("สนุกมาก ๆ ฮ่า ๆ ๆ 1000000", "th") == "สนุกมาก ๆ ฮ่า ๆ ๆ 1000000"


def test_prepare_source_unwraps_lyric_corner_brackets_and_preserves_inline_quotes():
    assert prepare_source_for_translation("「青い空の下」「歩いていく」") == "青い空の下 歩いていく"
    assert prepare_source_for_translation("「静かな朝」") == "静かな朝"
    assert prepare_source_for_translation("彼が「ありがとう」って言った") == "彼が「ありがとう」って言った"


def test_language_guard_retries_english_drift_on_final_and_suppresses_bad_draft(monkeypatch):
    assert needs_language_retry("青い空の下を歩いている", "Walking under the blue sky right now...", "th")
    assert needs_language_retry("もうすぐ始まる", "I'm already...", "th")
    assert not needs_language_retry("Demo Studio", "Demo Studio", "th")
    assert not needs_language_retry("スパチャありがとう", "ขอบคุณสำหรับ Super Chat นะ", "th")

    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    requests, output, errors = [], [], []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": "Walking under the blue sky right now"}}]})
        if len(requests) == 2:
            return httpx.Response(200, json={"choices": [{"message": {"content": "I'm already here"}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "เดินอยู่ใต้ท้องฟ้าสีคราม"}}]})

    translator = Translator(Settings(target="th", translation_model="local"), output.append, errors.append)
    translator.client.close()
    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        # Bad English draft is silently suppressed (no flash on screen, no retry).
        translator.submit(Caption(1, 0.0, 1.0, "「青い空の下」", False))
        translator.draft_future.result(timeout=3)
        assert output == []
        # Final English slip triggers 1 strict Thai retry and publishes clean Thai.
        translator.submit(Caption(1, 0.0, 2.0, "「青い空の下」「歩いていく」", True))
    finally:
        translator.close()

    assert not errors
    assert len(requests) == 3
    assert requests[1]["messages"][-1]["content"] == "青い空の下 歩いていく"
    assert "ภาษาไทย" in requests[2]["messages"][-1]["content"]
    assert 128 <= requests[1]["max_tokens"] <= 320
    assert len(output) == 1 and output[0].translation == "เดินอยู่ใต้ท้องฟ้าสีคราม"


def test_translator_sends_penalties_on_loopback_and_cleans_garbled_thai(monkeypatch):
    monkeypatch.setattr("koeha.translation.translator.get_key", lambda _: "")
    payloads = []
    output, errors = [], []

    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "สวัสดี ેણ ทุกคน ધ"}}]})

    translator = Translator(Settings(target="th", translation_model="local"), output.append, errors.append)
    translator.client.close()
    translator.client = httpx.Client(transport=httpx.MockTransport(respond))
    translator.submit(Caption(1, 0.0, 2.0, "こんにちは世界", True))
    translator.close()

    assert not errors
    assert payloads[0]["temperature"] == 0
    assert payloads[0]["frequency_penalty"] == 0.1
    assert payloads[0]["repetition_penalty"] == 1.05
    assert payloads[0]["max_tokens"] == 128
    assert output[0].translation == "สวัสดี ทุกคน"
