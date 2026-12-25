import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import httpx
import keyring

from koeha.core.languages import LANGUAGE_NAMES
from koeha.translation.connection_profiles import base_url, is_loopback_url
from koeha.translation.local_server import is_qwen35_model
from koeha.translation.prompt_profiles import (
    subtitle_request_instruction,
    translation_instruction,
)

SERVICE = "KOEHA.translation"
SOURCE_HISTORY_LIMIT = 4
HISTORY_CACHE_LIMIT = 64
REQUEST_TIMEOUT = 20.0
ERROR_NOTICE_COOLDOWN = 10.0
TRANSLATION_FREQUENCY_PENALTY = 0.1
TRANSLATION_REPETITION_PENALTY = 1.05
QWEN35_TRANSLATION_PRESENCE_PENALTY = 0.2
QWEN35_TRANSLATION_REPETITION_PENALTY = 1.0
QWEN35_TRANSLATION_TOP_K = 20
QWEN35_TRANSLATION_MIN_P = 0.0
# Allow Thai, ASCII letters/digits/punctuation, whitespace and common subtitle symbols when target is Thai.
_THAI_DISALLOWED_RE = re.compile(r"[^\u0E00-\u0E7F\x20-\x7E\r\n\t–—…‘’“”♪♫（）・、。！？]")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_CORNER_QUOTE_CHAIN_RE = re.compile(r"^(?:[「『][^「」『』]+[」』]\s*)+$")
_CORNER_QUOTE_INNER_RE = re.compile(r"[「『]([^「」『』]+)[」』]")
_CORNER_BOUNDARY_RE = re.compile(r"[」』]\s*[「『]")
_CORNER_BRACKETS_RE = re.compile(r"[「」『』]")
_REPEAT_LOOP_RE = re.compile(r"([^\d\n]{2,24}?)([ \t]*\1){3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_HAS_THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
_HAS_CJK_KANA_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]")
_TARGET_SCRIPT_RE = {
    "th": _HAS_THAI_RE,
    "ja": re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]"),
    "ko": re.compile(r"[\uAC00-\uD7AF]"),
    "zh": re.compile(r"[\u4E00-\u9FFF]"),
    "zh-TW": re.compile(r"[\u4E00-\u9FFF]"),
    "ar": re.compile(r"[\u0600-\u06FF]"),
    "el": re.compile(r"[\u0370-\u03FF]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "ru": re.compile(r"[\u0400-\u04FF]"),
    "uk": re.compile(r"[\u0400-\u04FF]"),
}
_LATIN_WORDS_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_ENGLISH_FUNCTION_WORDS = frozenset({
    "a", "am", "an", "and", "are", "already", "be", "been", "but", "can", "can't", "could",
    "did", "do", "does", "don't", "for", "from", "had", "has", "have", "he", "her", "here",
    "him", "his", "how", "i", "i'd", "i'll", "i'm", "i've", "in", "into", "is", "it", "it's",
    "just", "me", "my", "no", "not", "now", "of", "on", "or", "our", "out", "right", "she",
    "so", "that", "that's", "the", "their", "them", "there", "they", "they're", "this", "to",
    "too", "us", "was", "we", "we're", "were", "what", "when", "where", "who", "why", "will",
    "with", "won't", "would", "yes", "yet", "you", "you're", "your",
})
_OUTER_QUOTE_PAIRS = (('"', '"'), ("“", "”"), ("'", "'"), ("‘", "’"))
_RETRY_LANGUAGE_NAMES = {
    "th": "Thai script (ภาษาไทย)",
    "ja": "Japanese (日本語)",
    "ko": "Korean (한국어)",
    "zh": "Chinese (中文)",
    "zh-TW": "Traditional Chinese (繁體中文)",
    "ar": "Arabic (العربية)",
    "el": "Greek (Ελληνικά)",
    "hi": "Hindi (हिन्दी)",
    "ru": "Russian (Русский)",
    "uk": "Ukrainian (Українська)",
}


def prepare_source_for_translation(text: str) -> str:
    """Unwrap decorative ASR lyric corner brackets (e.g. 「A」「B」) while preserving real inline quotes."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if _CORNER_QUOTE_CHAIN_RE.fullmatch(cleaned):
        parts = [part.strip() for part in _CORNER_QUOTE_INNER_RE.findall(cleaned) if part.strip()]
        cleaned = " ".join(parts)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _strip_outer_quotes(text: str) -> str:
    for open_q, close_q in _OUTER_QUOTE_PAIRS:
        if len(text) >= 2 and text[0] == open_q and text[-1] == close_q and close_q not in text[1:-1]:
            return text[1:-1].strip()
    return text


def clean_translation(text: str, target: str) -> str:
    """Clean LLM artifacts: thinking tags, stray brackets/scripts, source echoes, and repetition loops."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    cleaned = cleaned.replace("\ufffd", "").strip()
    if target == "th":
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        if len(lines) > 1 and any(_HAS_THAI_RE.search(line) for line in lines):
            # Drop leaked Japanese/CJK source lines when a real Thai translation line is present.
            lines = [line for line in lines if _HAS_THAI_RE.search(line) or not _HAS_CJK_KANA_RE.search(line)]
        cleaned = "\n".join(lines)
        cleaned = _CORNER_BOUNDARY_RE.sub(" ", cleaned)
        cleaned = _CORNER_BRACKETS_RE.sub("", cleaned)
        cleaned = _THAI_DISALLOWED_RE.sub("", cleaned)
    cleaned = _REPEAT_LOOP_RE.sub(lambda match: match.group(1) + match.group(2), cleaned)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.splitlines()]
    cleaned = "\n".join(line for line in lines if line).strip()
    if target == "th":
        cleaned = _strip_outer_quotes(cleaned)
    return cleaned


def needs_language_retry(source: str, translation: str, target: str) -> bool:
    """Detect when a non-English target (e.g. Thai) accidentally drifted into an English reply."""
    script_re = _TARGET_SCRIPT_RE.get(target)
    if script_re is None or not translation.strip():
        return False
    if script_re.search(translation):
        return False
    latin_words = _LATIN_WORDS_RE.findall(translation)
    if not latin_words:
        return False
    # Preserve short proper nouns / English titles copied verbatim from the source (e.g. "RK Music").
    if len(latin_words) <= 3 and translation.strip().casefold() in source.casefold():
        return False
    if len(latin_words) >= 3:
        return True
    if len(latin_words) >= 2 and any(word.casefold() in _ENGLISH_FUNCTION_WORDS for word in latin_words):
        return True
    return False


def _max_tokens_for(text: str, *, loopback: bool) -> int:
    """Bound completion length so runaway loops cannot stall the sequential translation queue."""
    if loopback:
        return max(128, min(320, len(text) * 6))
    return max(256, min(512, len(text) * 8))


def get_key(url):
    return keyring.get_password(SERVICE, url) or ""


def save_key(url, key):
    if key:
        keyring.set_password(SERVICE, url, key)
    elif keyring.get_password(SERVICE, url):
        keyring.delete_password(SERVICE, url)


def _client(url, timeout):
    """Loopback traffic must never be routed through a system or environment proxy,
    which would receive the request (and any bearer key) in cleartext. Remote
    servers keep honoring the configured proxy."""
    return httpx.Client(timeout=timeout, follow_redirects=False, trust_env=not is_loopback_url(url))


def _authorization_headers(key):
    if not key:
        return {}
    if not key.isascii() or not key.isprintable() or key != key.strip():
        raise ValueError("The API key contains invalid header characters.")
    return {"Authorization": "Bearer " + key}


def request_error_message(error, key):
    """Keep HTTP status details useful without displaying server-supplied URLs or credentials."""
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    message = str(error)
    return message.replace(key, "[redacted]") if key else message


def list_models(url, key="", *, client=None):
    """Use the common models endpoint supported by LM Studio, Ollama and compatible APIs."""
    url = base_url(url)
    headers = _authorization_headers(key)
    def request(session):
        response = session.get(url + "/models", headers=headers, follow_redirects=False)
        response.raise_for_status()
        data = response.json().get("data")
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise ValueError("The server did not return a compatible model list")
        return sorted({item["id"] for item in data if isinstance(item.get("id"), str) and item["id"]})
    if client is not None:
        return request(client)
    with _client(url, timeout=8) as session:
        return request(session)


class Translator:
    def __init__(self, settings, on_caption, on_error, *, url_override: str | None = None):
        self.settings = settings
        self.url_override = url_override
        self.system_prompt = translation_instruction(settings)
        self.draft_revision = 0
        self.on_caption = on_caption
        self.on_error = on_error
        credential = "profile:" + settings.translation_profile if settings.translation_profile else settings.translation_url
        profile = next((p for p in settings.translation_profiles if p.id == settings.translation_profile), None)
        sampling = {"temperature": profile.temperature, "top_p": profile.top_p} if profile else {"temperature": 0}
        self.sampling = {name: value for name, value in sampling.items() if value is not None}
        effective_url = url_override or settings.translation_url
        self.key = "" if url_override else (get_key(credential) if settings.target != "off" else "")
        self.client = _client(effective_url, timeout=REQUEST_TIMEOUT)
        self.finals = ThreadPoolExecutor(max_workers=1, thread_name_prefix="koeha-translate")
        self.drafts = ThreadPoolExecutor(max_workers=1, thread_name_prefix="koeha-draft")
        self.lock = threading.Lock()
        self.last_committed = 0
        self.source_history = {}
        self.translation_history = {}
        self.draft_future = None
        self.last_draft = 0
        self._last_draft_key = (None, "")
        self.draft_enabled = settings.draft_translation
        self.last_error_notice = 0.0
        self.last_error_message = ""
        self.final_jobs = {}
        self.closed = False

    def _invalidate_draft(self):
        self.draft_revision += 1
        self.last_draft = 0
        self._last_draft_key = (None, "")

    def set_draft_enabled(self, enabled):
        enabled = bool(enabled)
        with self.lock:
            if self.draft_enabled != enabled:
                self.draft_enabled = enabled
                self._invalidate_draft()

    def submit(self, caption, *, system_prompt=None):
        if self.settings.target == "off":
            return
        prepared = prepare_source_for_translation(caption.text)
        with self.lock:
            if self.closed:
                return
            if caption.final:
                self.last_committed = max(self.last_committed, caption.id)
            if not prepared:
                # The same words can be recognized again after a blank preview.
                if self._last_draft_key[0] == caption.id:
                    self._invalidate_draft()
                return
            if system_prompt is not None and system_prompt != self.system_prompt:
                self.system_prompt = system_prompt
                self._invalidate_draft()
            if caption.final:
                # Capture source context as speech is recognized, even if translation falls behind.
                # Retain up to HISTORY_CACHE_LIMIT entries so queued finals do not evict context for earlier jobs.
                self.source_history[caption.id] = prepared
                while len(self.source_history) > HISTORY_CACHE_LIMIT:
                    oldest = min(self.source_history)
                    del self.source_history[oldest]
                    self.translation_history.pop(oldest, None)
                if len(self.final_jobs) >= 64:
                    self.on_caption(replace(caption, translation_error="Translation queue is full"))
                    return
                job = object()
                future = self.finals.submit(self._translate, caption, prepared, self.system_prompt, job=job)
                self.final_jobs[job] = future, caption
            elif (not self.draft_enabled or caption.id <= self.last_committed or
                  self._last_draft_key == (caption.id, prepared) or
                  time.monotonic() - self.last_draft < .8 or
                  (self.draft_future and not self.draft_future.done())):
                return
            else:
                self.last_draft = time.monotonic()
                self._last_draft_key = (caption.id, prepared)
                self.draft_future = self.drafts.submit(
                    self._translate, caption, prepared, self.system_prompt, revision=self.draft_revision,
                )

    def _draft_is_stale(self, caption, revision):
        return (not self.draft_enabled or caption.id <= self.last_committed or
                self.closed or revision != self.draft_revision)

    def _history_snapshot(self, caption_id, prompt):
        """Return recent (source, matching-style translation or None) entries older than caption_id."""
        with self.lock:
            entries = []
            for cid, source in sorted(self.source_history.items()):
                if cid >= caption_id:
                    continue
                saved = self.translation_history.get(cid)
                translation = saved[0] if (saved is not None and saved[1] == prompt) else None
                entries.append((source, translation))
            return tuple(entries[-SOURCE_HISTORY_LIMIT:])

    def _build_messages(self, prompt, history, current_text):
        """Build bilingual multi-turn messages using real verified target-language assistant turns."""
        instruction = subtitle_request_instruction(self.settings.target)
        messages = [{"role": "system", "content": prompt + "\n\n" + instruction}]
        untranslated = []
        for src, tgt in history:
            if tgt:
                messages.append({"role": "user", "content": src})
                messages.append({"role": "assistant", "content": tgt})
            else:
                untranslated.append(src)
        if untranslated:
            context_block = "\n".join(untranslated)
            user_content = f"[Earlier context — do not translate]\n{context_block}\n\n[Translate only this]\n{current_text}"
        else:
            user_content = current_text
        messages.append({"role": "user", "content": user_content})
        return messages

    def _post_chat(self, url, headers, messages, max_tokens):
        qwen35 = is_qwen35_model(self.settings.translation_model)
        payload = {
            "model": self.settings.translation_model,
            "messages": messages,
            "max_tokens": max_tokens,
            **self.sampling,
        }
        if qwen35:
            payload["presence_penalty"] = QWEN35_TRANSLATION_PRESENCE_PENALTY
        else:
            payload["frequency_penalty"] = TRANSLATION_FREQUENCY_PENALTY
        if is_loopback_url(url):
            if qwen35:
                payload["repetition_penalty"] = QWEN35_TRANSLATION_REPETITION_PENALTY
                payload["top_k"] = QWEN35_TRANSLATION_TOP_K
                payload["min_p"] = QWEN35_TRANSLATION_MIN_P
            else:
                payload["repetition_penalty"] = TRANSLATION_REPETITION_PENALTY
            payload["cache_prompt"] = True
        response = self.client.post(url + "/chat/completions", headers=headers, follow_redirects=False, json=payload)
        response.raise_for_status()
        raw = response.json()["choices"][0]["message"]["content"]
        return clean_translation(raw, self.settings.target)

    def _translate(self, caption, prepared, prompt, *, job=None, revision=None):
        with self.lock:
            if (caption.final and job not in self.final_jobs) or (
                not caption.final and self._draft_is_stale(caption, revision)
            ):
                return
        history = self._history_snapshot(caption.id, prompt)
        verified_language = True
        try:
            url = base_url(self.url_override or self.settings.translation_url)
            headers = _authorization_headers(self.key)
            max_tokens = _max_tokens_for(prepared, loopback=is_loopback_url(url))
            messages = self._build_messages(prompt, history, prepared)
            text = self._post_chat(url, headers, messages, max_tokens)
            if needs_language_retry(prepared, text, self.settings.target):
                if not caption.final:
                    return  # Drop wrong-language live previews instead of flashing English.
                lang_name = _RETRY_LANGUAGE_NAMES.get(
                    self.settings.target,
                    LANGUAGE_NAMES.get(self.settings.target, self.settings.target),
                )
                retry_messages = messages[:-1] + [{
                    "role": "user",
                    "content": f"Translate strictly into {lang_name} ONLY (no English translation):\n{prepared}",
                }]
                retried = self._post_chat(url, headers, retry_messages, max_tokens)
                if retried:
                    text = retried
                verified_language = not needs_language_retry(prepared, text, self.settings.target)
        except Exception as error:
            if caption.final:
                message = request_error_message(error, self.key)
                self._finish_final(job, replace(caption, translation_error=message))
            return
        result = replace(caption, translation=text, translation_draft=not caption.final, translated_source=caption.text)
        if caption.final:
            self._finish_final(job, result, prompt_used=prompt, verified_language=verified_language)
        else:
            with self.lock:
                if not self._draft_is_stale(caption, revision):
                    self.on_caption(result)

    def _finish_final(self, job, caption, *, prompt_used="", verified_language=False):
        with self.lock:
            if self.final_jobs.pop(job, None) is None:
                return  # Stop already published a cancellation for this caption.
            if (
                verified_language
                and not caption.translation_error
                and caption.translation
                and caption.id in self.source_history
            ):
                self.translation_history[caption.id] = (caption.translation, prompt_used)
            self.on_caption(caption)
            message = caption.translation_error
            now = time.monotonic()
            if message and (message != self.last_error_message or now - self.last_error_notice >= ERROR_NOTICE_COOLDOWN):
                self.last_error_notice = now
                self.on_error("Translation failed: " + message)
            self.last_error_message = message

    def close(self, grace=30.0):
        """Drain accepted finals up to the grace period and cancel unfinished results in order."""
        with self.lock:
            if self.closed:
                return
            self.closed = True
            jobs = tuple(self.final_jobs.values())
        self.drafts.shutdown(wait=False, cancel_futures=True)
        deadline = time.monotonic() + grace
        for future, _ in jobs:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                future.result(timeout=remaining)
            except Exception:
                pass  # failures are reported by _translate; timeouts are cancelled below
        with self.lock:
            expired = tuple(self.final_jobs.values())
            self.final_jobs.clear()
        self.finals.shutdown(wait=False, cancel_futures=True)
        try:
            for _, caption in expired:
                self.on_caption(replace(caption, translation_error="Translation cancelled when the session stopped"))
        finally:
            requests = [future for future, _ in expired]
            if self.draft_future is not None:
                requests.append(self.draft_future)
            self._close_client_when_idle(requests)

    def _close_client_when_idle(self, requests):
        # Running HTTP calls may still be unwinding after their results have been cancelled.
        active = {future for future in requests if not future.done()}
        if not active:
            self.client.close()
            return

        def finished(future):
            with self.lock:
                active.remove(future)
                idle = not active
            if idle:
                self.client.close()

        for future in tuple(active):
            future.add_done_callback(finished)
