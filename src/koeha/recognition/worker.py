"""Inference-only process. Its environment deliberately contains no desktop dependencies."""
import base64
import contextlib
import ctypes
import json
import os
import re
import sys
import time
import unicodedata
import zlib
from pathlib import Path

# Whisper decodes at most 448 tokens: up to 4 start tokens, the prompt, then the transcript.
WHISPER_MAX_NEW_TOKENS = 440
# Whisper itself trims prompts to half its context; a shorter cap keeps room for long sentences.
WHISPER_PROMPT_TOKENS = 128
WHISPER_PROMPT_ECHO_MIN_CHARS = 2
WHISPER_ECHO_RESCUE_MAX_CHARS = 20
WHISPER_ECHO_RESCUE_MAX_WORDS = 3
# Log-probability floors for rescuing real speech that matches Scene context while dropping hallucinations.
WHISPER_ECHO_MIN_MEAN_LOGPROB = -0.6
WHISPER_ECHO_MIN_FIRST_LOGPROB = -1.1
WHISPER_ECHO_MIN_TOKEN_LOGPROB = -1.2
# OpenAI Whisper short-form anti-hallucination thresholds (greedy first; fallback only on loops/low confidence).
WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.4
WHISPER_LOGPROB_THRESHOLD = -1.0
WHISPER_NO_SPEECH_THRESHOLD = 0.6
WHISPER_FALLBACK_TEMPERATURES = (0.0, 0.2, 0.4)
_KANA_FOLD = str.maketrans({chr(code): chr(code - 0x60) for code in range(0x30A1, 0x30F7)})
_PROMPT_ECHO_PUNCTUATION = str.maketrans("", "", ".,!?;:'\"()[]{}<>「」『』（）【】［］《》｜|、。！？…-—~～・")
_PROMPT_BOUNDARY_REPLACE = str.maketrans(
    {ch: " " for ch in ".,!?;:'\"()[]{}<>「」『』（）【】［］《》｜、。！？…-—~～・/\\|\n\r\t"}
)
_PROMPT_STRUCTURAL_RE = re.compile(
    r"(?<!\d):|:(?!\d)|[；;\n\r|•()\[\]{}【】《》]|^\s*[,、]|[,、][^,、]*[,、]|(?:\s|^)-\s"
)
_PROMPT_LIST_SEPARATOR_RE = re.compile(r"[,、;|\r\n]+")
WARMUP_TOKENS = 8
MUSIC_NOTES = "♪♫♬♩🎵🎶"
STAGE_MARKERS = {
    "[music]", "(music)", "[音楽]", "（音楽）", "[bgm]", "(bgm)",
    "[applause]", "(applause)", "[拍手]", "（拍手）", "[singing]", "(singing)",
    "[歌]", "（歌）", "[instrumental]", "(instrumental)",
}
# Substring hallucinations from scraped subtitle/ad datasets that never belong in live captions.
HALLUCINATION_SUBSTRINGS = (
    "สล็อตออนไลน์",
    "เว็บพนัน",
    "คาสิโนออนไลน์",
    "บาคาร่า",
    "แทงบอลออนไลน์",
    "ฝากถอนไม่มีขั้นต่ำ",
    "เครดิตฟรี",
    "amara.org",
    "subtitles by",
    "translated by",
    "字幕提供",
    "翻訳協力",
    "mbc 뉴스",
)
# Standalone subtitle/outro hallucinations dropped when they make up the whole utterance.
HALLUCINATION_UTTERANCES = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご視聴いただきありがとうございました",
    "ご視聴いただきありがとうございます",
    "最後までご視聴ありがとうございました",
    "最後までご視聴いただきありがとうございました",
    "お視聴ありがとうございました",
    "チャンネル登録よろしくお願いします",
    "チャンネル登録お願いします",
    "チャンネル登録と高評価よろしくお願いします",
    "チャンネル登録と高評価お願いします",
    "次の動画でお会いしましょう",
    "また次回の動画でお会いしましょう",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "ขอบคุณที่รับชม",
    "โปรดติดตามตอนต่อไป",
    "อย่าลืมกดติดตาม",
    "시청해주셔서 감사합니다",
    "구독과 좋아요",
}
_STRAY_BRACKET_RE = re.compile(r"(?:】【|【】|\[\]|「」|『』|（）|\(\))+")
_UTTERANCE_TRIM_CHARS = " .!?。！？…・、,~～♪♫♬♩🎵🎶()（）[]【】「」『』"
# Digits never form a loop unit: "1000000" is a number, not a held note.
REPEAT_LOOP_RE = re.compile(r"([^\d\n]{1,12}?)\1{4,}")
# Token usage of the latest transcription; main() reports it with each answer for decode logging.
USAGE = {}


def send(message):
    sys.__stdout__.write(json.dumps(message, ensure_ascii=True) + "\n")
    sys.__stdout__.flush()


def record_usage(sequences, limit=None, blank=None):
    """Note the length of the returned token sequence and the limit it ran with.

    The count is what the model returned, which for some models includes its start tokens.
    Transducers fill every frame without output with ``blank``; those are not counted.
    This is measurement only, so an unfamiliar result type is skipped and never fails a decode.
    """
    USAGE["limit"] = limit
    try:
        shape = getattr(sequences, "shape", None)
        if shape is not None:
            USAGE["tokens"] = int(shape[-1]) - (int((sequences == blank).sum()) if blank is not None else 0)
        else:
            first = sequences[0]
            USAGE["tokens"] = len(first) if hasattr(first, "__len__") else len(sequences)
    except Exception:
        USAGE.pop("tokens", None)


def _strip_stray_brackets(text: str) -> str:
    cleaned = _STRAY_BRACKET_RE.sub("", text).strip()
    if cleaned.startswith("】") and "【" not in cleaned:
        cleaned = cleaned.lstrip("】").strip()
    if cleaned.endswith("【") and "】" not in cleaned:
        cleaned = cleaned.rstrip("【").strip()
    return cleaned


def clean_music_hallucinations(text: str) -> str:
    """Filter non-speech music markers, known subtitle hallucinations, and held-note loops."""
    cleaned = _strip_stray_brackets(text.strip().strip(MUSIC_NOTES).strip())
    if not cleaned or cleaned.casefold() in STAGE_MARKERS:
        return ""
    if all(ch in MUSIC_NOTES or ch in ".…・-—~～!！?？()（）[]【】「」『』 " for ch in cleaned):
        return ""
    normalized = unicodedata.normalize("NFKC", cleaned).casefold()
    if any(marker in normalized for marker in HALLUCINATION_SUBSTRINGS):
        return ""
    utterance = " ".join(normalized.strip(_UTTERANCE_TRIM_CHARS).split())
    if utterance in HALLUCINATION_UTTERANCES:
        return ""
    return REPEAT_LOOP_RE.sub(r"\1\1\1", cleaned)


def _configure_cuda_torch(torch, device):
    """Enable lossless CUDA fast paths (TF32 matmul + cuDNN autotuner) when running on NVIDIA GPUs."""
    if device != "cuda":
        return
    backends = getattr(torch, "backends", None)
    matmul = getattr(getattr(backends, "cuda", None), "matmul", None)
    if matmul is not None and hasattr(matmul, "allow_tf32"):
        matmul.allow_tf32 = True
    cudnn = getattr(backends, "cudnn", None)
    if cudnn is not None:
        if hasattr(cudnn, "allow_tf32"):
            cudnn.allow_tf32 = True
        if hasattr(cudnn, "benchmark"):
            cudnn.benchmark = True


def _attach_whisper_cuda_runner(model):
    """Capture static CUDA graphs for Whisper encoder+cross-KV and decoder steps (no Triton needed)."""
    try:
        runner = _build_whisper_cuda_runner(model)
    except Exception as error:
        print(f"Whisper CUDA graph capture skipped; using eager CUDA decode: {error}", file=sys.stderr)
        return
    if runner is not None:
        model._koeha_cuda_runner = runner


def _build_whisper_cuda_runner(model):
    inner = getattr(model, "model", None)
    encoder = getattr(inner, "encoder", None)
    decoder = getattr(inner, "decoder", None)
    proj_out = getattr(model, "proj_out", None)
    cfg = getattr(model, "config", None)
    gc = getattr(model, "generation_config", None)
    if (
        encoder is None
        or decoder is None
        or proj_out is None
        or cfg is None
        or gc is None
        or not hasattr(decoder, "layers")
        or not hasattr(decoder, "embed_tokens")
        or not hasattr(decoder, "embed_positions")
        or not hasattr(decoder, "layer_norm")
        or not getattr(gc, "is_multilingual", False)
        or getattr(gc, "no_timestamps_token_id", None) is None
        or "transcribe" not in (getattr(gc, "task_to_id", None) or {})
        or not (getattr(gc, "lang_to_id", None) or {})
    ):
        return None

    import torch
    from transformers.cache_utils import EncoderDecoderCache

    if not torch.cuda.is_available():
        return None

    class _GraphSelfCache:
        def __init__(self, num_layers, num_heads, max_len, head_dim, device, dtype):
            self.keys = [
                torch.zeros((1, num_heads, max_len, head_dim), device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
            self.values = [
                torch.zeros((1, num_heads, max_len, head_dim), device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
            self.pos = torch.zeros((1,), device=device, dtype=torch.long)
            self.prefill_len = 0

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            if self.prefill_len > 0:
                n = self.prefill_len
                self.keys[layer_idx][:, :, :n, :].copy_(key_states)
                self.values[layer_idx][:, :, :n, :].copy_(value_states)
                return self.keys[layer_idx][:, :, :n, :], self.values[layer_idx][:, :, :n, :]
            self.keys[layer_idx].index_copy_(2, self.pos, key_states)
            self.values[layer_idx].index_copy_(2, self.pos, value_states)
            return self.keys[layer_idx], self.values[layer_idx]

    class _GraphCrossLayer:
        def __init__(self, num_heads, src_len, head_dim, device, dtype):
            self.keys = torch.zeros((1, num_heads, src_len, head_dim), device=device, dtype=dtype)
            self.values = torch.zeros((1, num_heads, src_len, head_dim), device=device, dtype=dtype)

    class _GraphCrossCache:
        def __init__(self, num_layers, num_heads, src_len, head_dim, device, dtype):
            self.layers = [
                _GraphCrossLayer(num_heads, src_len, head_dim, device, dtype) for _ in range(num_layers)
            ]

    class _WhisperGraphCache(EncoderDecoderCache):
        def __init__(self, num_layers, num_heads, max_len, src_len, head_dim, device, dtype):
            self.self_attention_cache = _GraphSelfCache(
                num_layers, num_heads, max_len, head_dim, device, dtype
            )
            self.cross_attention_cache = _GraphCrossCache(
                num_layers, num_heads, src_len, head_dim, device, dtype
            )
            self.is_updated = {i: True for i in range(num_layers)}

    class WhisperCUDAGraphRunner:
        """Exact CUDA-graph encoder + decoder runner for Whisper (1.8x-2.4x faster on Windows without Triton)."""

        def __init__(self, target_model):
            self.model = target_model
            self.cfg = target_model.config
            self.gc = target_model.generation_config
            self.device = target_model.device
            self.dtype = target_model.dtype
            self.max_len = int(self.cfg.max_target_positions)
            num_layers = int(self.cfg.decoder_layers)
            num_heads = int(self.cfg.decoder_attention_heads)
            head_dim = int(self.cfg.d_model) // num_heads
            src_len = int(self.cfg.max_source_positions)
            self.expected_feat_shape = (1, int(self.cfg.num_mel_bins), src_len * 2)

            self.cache = _WhisperGraphCache(
                num_layers, num_heads, self.max_len, src_len, head_dim, self.device, self.dtype
            )
            self.step_tok = torch.zeros((1, 1), device=self.device, dtype=torch.long)
            ar = torch.arange(self.max_len, device=self.device)
            neg_inf = torch.finfo(self.dtype).min
            self.mask_table = torch.where(
                ar.unsqueeze(0) <= ar.unsqueeze(1),
                torch.zeros((self.max_len, self.max_len), device=self.device, dtype=self.dtype),
                torch.full((self.max_len, self.max_len), neg_inf, device=self.device, dtype=self.dtype),
            )
            self.step_mask = torch.zeros((1, 1, 1, self.max_len), device=self.device, dtype=self.dtype)
            self.dummy_enc = torch.empty(
                (1, src_len, int(self.cfg.d_model)), device=self.device, dtype=self.dtype
            )
            self.enc_input = torch.zeros(self.expected_feat_shape, device=self.device, dtype=self.dtype)

            sup = list(getattr(self.gc, "suppress_tokens", None) or [])
            bsup = list(getattr(self.gc, "begin_suppress_tokens", None) or [])
            self.suppress_ids = torch.tensor(sup, device=self.device, dtype=torch.long) if sup else None
            self.begin_suppress_ids = (
                torch.tensor(bsup, device=self.device, dtype=torch.long) if bsup else None
            )
            self.lang_to_id = dict(self.gc.lang_to_id)
            non_lang = torch.ones((int(self.cfg.vocab_size),), device=self.device, dtype=torch.bool)
            non_lang[list(self.lang_to_id.values())] = False
            self.non_lang_mask = non_lang
            self.sot_id = int(self.gc.decoder_start_token_id)
            eos_raw = self.gc.eos_token_id
            self.eos_id = int(eos_raw[0] if isinstance(eos_raw, (list, tuple)) else eos_raw)
            self.no_ts_id = int(self.gc.no_timestamps_token_id)
            self.no_speech_id = self.no_ts_id - 1
            self.prev_sot_id = getattr(self.gc, "prev_sot_token_id", None)
            self.transcribe_id = int(self.gc.task_to_id["transcribe"])
            self._capture()

        def _run_encoder_and_cross_kv(self):
            enc_hidden = self.model.model.encoder(self.enc_input).last_hidden_state
            num_heads = int(self.cfg.decoder_attention_heads)
            head_dim = int(self.cfg.d_model) // num_heads
            for idx, layer in enumerate(self.model.model.decoder.layers):
                ea = layer.encoder_attn
                k = ea.k_proj(enc_hidden).view(1, -1, num_heads, head_dim).transpose(1, 2)
                v = ea.v_proj(enc_hidden).view(1, -1, num_heads, head_dim).transpose(1, 2)
                self.cache.cross_attention_cache.layers[idx].keys.copy_(k)
                self.cache.cross_attention_cache.layers[idx].values.copy_(v)

        def _run_decoder_step(self):
            dec = self.model.model.decoder
            pos = self.cache.self_attention_cache.pos
            hidden = dec.embed_tokens(self.step_tok) + dec.embed_positions.weight.index_select(0, pos).unsqueeze(0)
            for layer in dec.layers:
                hidden = layer(
                    hidden,
                    self.step_mask,
                    self.dummy_enc,
                    encoder_attention_mask=None,
                    past_key_values=self.cache,
                    use_cache=True,
                )
            hidden = dec.layer_norm(hidden)
            return self.model.proj_out(hidden)[:, -1, :]

        def _capture(self):
            with torch.inference_mode():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._run_encoder_and_cross_kv()
                        self.cache.self_attention_cache.pos.fill_(0)
                        self.step_mask.copy_(self.mask_table[0].view(1, 1, 1, self.max_len))
                        self._run_decoder_step()
                torch.cuda.current_stream().wait_stream(stream)

                self.enc_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.enc_graph):
                    self._run_encoder_and_cross_kv()

                self.dec_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.dec_graph):
                    self.step_logits = self._run_decoder_step()
                torch.cuda.synchronize()

        def resolve_language_id(self, language):
            if language is None or language == "auto":
                return None
            key = f"<|{language.lower()}|>"
            if key in self.lang_to_id:
                return int(self.lang_to_id[key])
            try:
                from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE

                code = TO_LANGUAGE_CODE.get(language.lower())
                if code and f"<|{code}|>" in self.lang_to_id:
                    return int(self.lang_to_id[f"<|{code}|>"])
            except Exception:
                pass
            return False

        def supports(self, input_features, language):
            if tuple(input_features.shape) != self.expected_feat_shape:
                return False
            return self.resolve_language_id(language) is not False

        def encode(self, input_features):
            self.enc_input.copy_(input_features)
            self.enc_graph.replay()

        def _step(self, tok_id, pos):
            self.step_tok.fill_(tok_id)
            self.cache.self_attention_cache.pos.fill_(pos)
            self.step_mask.copy_(self.mask_table[pos].view(1, 1, 1, self.max_len))
            self.dec_graph.replay()

        def _batch_prefill(self, tokens):
            n = len(tokens)
            dec = self.model.model.decoder
            tok_t = torch.tensor([tokens], device=self.device, dtype=torch.long)
            hidden = dec.embed_tokens(tok_t) + dec.embed_positions.weight[:n].unsqueeze(0)
            causal_mask = self.mask_table[:n, :n].view(1, 1, n, n)
            self.cache.self_attention_cache.prefill_len = n
            try:
                for layer in dec.layers:
                    hidden = layer(
                        hidden,
                        causal_mask,
                        self.dummy_enc,
                        encoder_attention_mask=None,
                        past_key_values=self.cache,
                        use_cache=True,
                    )
            finally:
                self.cache.self_attention_cache.prefill_len = 0

        def decode_from_cached_encoder(self, lang_id, prompt_list, max_new_tokens, temperature=0.0):
            no_speech_prob = 0.0
            if lang_id is None:
                self._step(self.sot_id, 0)
                lang_logits = self.step_logits[0].clone()
                lang_logits[self.non_lang_mask] = float("-inf")
                lang_id = int(lang_logits.argmax().item())
                no_speech_prob = float(
                    torch.softmax(self.step_logits[0].float(), dim=-1)[self.no_speech_id].item()
                )
                if not prompt_list:
                    pos = 1
                    for tok in (lang_id, self.transcribe_id, self.no_ts_id):
                        self._step(tok, pos)
                        pos += 1
                else:
                    self._batch_prefill(prompt_list)
                    pos = len(prompt_list)
                    self._step(self.sot_id, pos)
                    no_speech_prob = float(
                        torch.softmax(self.step_logits[0].float(), dim=-1)[self.no_speech_id].item()
                    )
                    pos += 1
                    for tok in (lang_id, self.transcribe_id, self.no_ts_id):
                        self._step(tok, pos)
                        pos += 1
            else:
                pos = 0
                if prompt_list:
                    self._batch_prefill(prompt_list)
                    pos = len(prompt_list)
                self._step(self.sot_id, pos)
                no_speech_prob = float(
                    torch.softmax(self.step_logits[0].float(), dim=-1)[self.no_speech_id].item()
                )
                pos += 1
                for tok in (lang_id, self.transcribe_id, self.no_ts_id):
                    self._step(tok, pos)
                    pos += 1

            budget = max(0, min(int(max_new_tokens), self.max_len - pos))
            generated = []
            logprobs = []
            for step in range(budget):
                logits = self.step_logits[0].float()
                if self.suppress_ids is not None:
                    logits.index_fill_(0, self.suppress_ids, float("-inf"))
                if step == 0 and self.begin_suppress_ids is not None:
                    logits.index_fill_(0, self.begin_suppress_ids, float("-inf"))
                lp = torch.log_softmax(logits, dim=-1)
                if temperature > 0.0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    nxt = int(logits.argmax().item())
                logprobs.append(float(lp[nxt].item()))
                generated.append(nxt)
                if nxt == self.eos_id:
                    break
                if step + 1 < budget:
                    self._step(nxt, pos)
                    pos += 1
            return generated, logprobs, no_speech_prob, lang_id

    return WhisperCUDAGraphRunner(model)


def load_whisper(folder, device):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    _configure_cuda_torch(torch, device)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, dtype=dtype,
        attn_implementation="sdpa").to(device).eval()
    if device == "cuda":
        _attach_whisper_cuda_runner(model)
    return model, processor


def _prompt_1d(ids):
    ndim = getattr(ids, "ndim", None)
    if ndim is None and hasattr(ids, "shape"):
        ndim = len(ids.shape)
    if ndim is not None:
        if ndim == 0:
            return None
        if ndim > 1:
            if hasattr(ids, "reshape"):
                return ids.reshape(-1)
            if hasattr(ids, "squeeze") and getattr(ids, "shape", (None,))[0] == 1:
                return ids.squeeze(0)
            return ids[0]
        return ids
    while isinstance(ids, (list, tuple)) and len(ids) == 1 and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return ids


def whisper_prompt(processor, context, device):
    """Scene context as rank-1 Whisper prompt tokens, or None when there is no context."""
    if not context.strip():
        return None
    ids = _prompt_1d(processor.get_prompt_ids(context[:1000], return_tensors="pt"))
    if ids is None or len(ids) == 0:
        return None
    trimmed = ids[:WHISPER_PROMPT_TOKENS]
    return trimmed.to(device) if hasattr(trimmed, "to") else trimmed


def whisper_prompt_context(processor, prompt, context):
    """Recover the actual text encoded by the prompt tokens sent to Whisper."""
    if prompt is None:
        return ""
    tokenizer = getattr(processor, "tokenizer", None)
    decoder = tokenizer if callable(getattr(tokenizer, "decode", None)) else (
        processor if callable(getattr(processor, "decode", None)) else None
    )
    if decoder is None:
        return context[:1000]
    tokens = _sequence_1d(_prompt_1d(prompt))
    if not tokens:
        return ""
    tokens = tokens[:WHISPER_PROMPT_TOKENS]
    start_of_prev = None
    if callable(getattr(decoder, "convert_tokens_to_ids", None)):
        candidate = decoder.convert_tokens_to_ids("<|startofprev|>")
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            start_of_prev = candidate
    special_ids = _int_ids(getattr(tokenizer or decoder, "all_special_ids", None))
    # WhisperTokenizer.decode(..., skip_special_tokens=True) discards all tokens after <|startofprev|>
    # when <|startoftranscript|> is absent, so strip leading prompt prefix tokens first.
    while tokens and (tokens[0] == start_of_prev or tokens[0] in special_ids):
        tokens = tokens[1:]
    if not tokens:
        return ""
    return decoder.decode(tokens, skip_special_tokens=True)


def _fold_echo_chars(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("\ufffd", "").translate(_KANA_FOLD).casefold()


def _normalize_echo_text(text: str) -> str:
    return "".join(_fold_echo_chars(text).translate(_PROMPT_ECHO_PUNCTUATION).split())


def _normalize_echo_words(text: str) -> str:
    return " ".join(_fold_echo_chars(text).translate(_PROMPT_BOUNDARY_REPLACE).split())


def _is_rescuable_prompt_echo(text: str, context: str) -> bool:
    """Check confidence for a short phrase or an exact standalone item in a prompt list."""
    folded = _fold_echo_chars(text)
    if _PROMPT_STRUCTURAL_RE.search(folded):
        return False
    if (len(_normalize_echo_text(text)) <= WHISPER_ECHO_RESCUE_MAX_CHARS
            and len(folded.split()) <= WHISPER_ECHO_RESCUE_MAX_WORDS):
        return True

    # Long matches need an entire list item. A substring of a description or a copy
    # spanning multiple items is still dropped before the scored pass.
    term = " ".join(folded.rstrip(" .!?。！？…").split())
    if _PROMPT_LIST_SEPARATOR_RE.search(term):
        return False
    items = [item.strip() for item in _PROMPT_LIST_SEPARATOR_RE.split(_fold_echo_chars(context)) if item.strip()]
    return len(items) > 1 and any(" ".join(item.rstrip(" .!?。！？…").split()) == term for item in items)


def _matches_prompt_piece(
    compact: str, ctx_compact: str, ctx_words: str, words: str | None = None
) -> bool:
    if compact.isascii():
        # Ignore 1-char ASCII tokens like "a"/"I", while still catching 1-char non-ASCII names (e.g. 凛).
        if len(compact) < WHISPER_PROMPT_ECHO_MIN_CHARS:
            return False
        word_text = compact if words is None else words
        if not word_text:
            return False
        if re.search(rf"(?<![a-z0-9]){re.escape(word_text)}(?![a-z0-9])", ctx_words):
            return True
        return len(compact) >= 8 and compact in ctx_compact
    return compact in ctx_compact


def _echoes_prompt_loop(text: str, ctx_compact: str, ctx_words: str) -> bool:
    """Catch collapsed hallucination loops of prompt fragments (e.g. MEDA：メダ：MEDA：)."""
    words = _normalize_echo_words(text).split()
    if len(words) < 2 or len(set(words)) >= len(words):
        return False
    return all(_matches_prompt_piece(part, ctx_compact, ctx_words, words=part) for part in words)


def echoes_prompt(text, context):
    """Whisper repeats its prompt on silence or music; such output is not speech."""
    compact = _normalize_echo_text(text)
    if not compact:
        return False
    ctx_compact = _normalize_echo_text(context)
    ctx_words = _normalize_echo_words(context)
    if _matches_prompt_piece(compact, ctx_compact, ctx_words, words=_normalize_echo_words(text)):
        return True
    return _echoes_prompt_loop(text, ctx_compact, ctx_words)


def _to_numpy(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if getattr(getattr(value, "dtype", None), "is_floating_point", False) and hasattr(value, "float"):
        value = value.float()
    return np.asarray(value)


def _sequence_1d(sequences):
    arr = _to_numpy(sequences)
    if arr.ndim == 2:
        arr = arr[0]
    elif arr.ndim != 1:
        return None
    if arr.size == 0:
        return None
    return [int(token) for token in arr.tolist()]


def _logits_1d(step_scores):
    import numpy as np

    arr = _to_numpy(step_scores)
    if arr.ndim == 2:
        arr = arr[0]
    elif arr.ndim != 1:
        return None
    arr = arr.astype(np.float64, copy=False)
    return arr if arr.size else None


def _int_ids(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return {value}
    if isinstance(value, (list, tuple, set)):
        return {item for item in value if isinstance(item, int) and not isinstance(item, bool)}
    return set()


def _whisper_ignored_token_ids(model, processor):
    stop_ids = set()
    timestamp_begin = None
    for config in (getattr(model, "generation_config", None), getattr(model, "config", None)):
        if config is None:
            continue
        stop_ids.update(_int_ids(getattr(config, "eos_token_id", None)))
        stop_ids.update(_int_ids(getattr(config, "pad_token_id", None)))
        if timestamp_begin is None:
            no_ts = getattr(config, "no_timestamps_token_id", None)
            if isinstance(no_ts, int) and not isinstance(no_ts, bool):
                timestamp_begin = no_ts + 1
    tokenizer = getattr(processor, "tokenizer", None)
    special_ids = _int_ids(getattr(tokenizer, "all_special_ids", None))
    return stop_ids, special_ids, timestamp_begin


def _token_logprob(step_scores, token_id):
    import numpy as np

    logits = _logits_1d(step_scores)
    if logits is None or not (0 <= token_id < logits.shape[0]):
        return None
    chosen = float(logits[token_id])
    if not np.isfinite(chosen):
        return None
    max_logit = float(np.max(logits))
    if not np.isfinite(max_logit):
        return None
    # Subtract max_logit so suppressed -inf entries map cleanly to exp(-inf) == 0 without NaNs.
    log_z = max_logit + float(np.log(np.sum(np.exp(logits - max_logit))))
    logprob = chosen - log_z
    return logprob if np.isfinite(logprob) else None


def _scored_outputs(result):
    if isinstance(result, dict):
        return result.get("sequences"), result.get("scores")
    return getattr(result, "sequences", None), getattr(result, "scores", None)


def _is_punctuation_token(decoder, token_id: int) -> bool:
    decode = getattr(decoder, "decode", None)
    if not callable(decode):
        return False
    try:
        piece = decode([int(token_id)], skip_special_tokens=True)
    except Exception:
        return False
    if not isinstance(piece, str) or not piece or "\ufffd" in piece:
        return False
    return not _normalize_echo_text(piece)


def _scored_echo_is_confident(scored, model, processor):
    """Verify via per-token logprobs that a prompt-matching output reflects confident speech."""
    sequences, scores = _scored_outputs(scored)
    if sequences is None or scores is None:
        return False
    scores = tuple(scores)
    if not scores:
        return False
    seq = _sequence_1d(sequences)
    if seq is None or len(seq) < len(scores):
        return False
    # With return_dict_in_generate=True on Whisper, sequences retains prompt_ids and init_tokens,
    # whereas scores only covers the trailing newly generated steps.
    tail = seq[-len(scores):]
    stop_ids, special_ids, timestamp_begin = _whisper_ignored_token_ids(model, processor)
    decoder = getattr(processor, "tokenizer", None)
    logprobs = []
    lexical_logprobs = []
    for token_id, step_scores in zip(tail, scores):
        if token_id in stop_ids:
            break
        if token_id in special_ids or (timestamp_begin is not None and token_id >= timestamp_begin):
            continue
        logprob = _token_logprob(step_scores, token_id)
        if logprob is None:
            return False
        logprobs.append(logprob)
        if not _is_punctuation_token(decoder, token_id):
            lexical_logprobs.append(logprob)
    if not logprobs:
        return False
    scored_logprobs = lexical_logprobs or logprobs
    mean_logprob = sum(scored_logprobs) / len(scored_logprobs)
    return (
        mean_logprob >= WHISPER_ECHO_MIN_MEAN_LOGPROB
        and scored_logprobs[0] >= WHISPER_ECHO_MIN_FIRST_LOGPROB
        and min(scored_logprobs) >= WHISPER_ECHO_MIN_TOKEN_LOGPROB
    )


def _logprobs_echo_is_confident(tokens, token_logprobs, model, processor) -> bool:
    """Apply the same prompt-echo confidence floors directly to runner per-token logprobs."""
    stop_ids, special_ids, timestamp_begin = _whisper_ignored_token_ids(model, processor)
    decoder = getattr(processor, "tokenizer", None)
    logprobs = []
    lexical_logprobs = []
    for token_id, logprob in zip(tokens, token_logprobs):
        if token_id in stop_ids:
            break
        if token_id in special_ids or (timestamp_begin is not None and token_id >= timestamp_begin):
            continue
        logprobs.append(logprob)
        if not _is_punctuation_token(decoder, token_id):
            lexical_logprobs.append(logprob)
    if not logprobs:
        return False
    scored_logprobs = lexical_logprobs or logprobs
    mean_logprob = sum(scored_logprobs) / len(scored_logprobs)
    return (
        mean_logprob >= WHISPER_ECHO_MIN_MEAN_LOGPROB
        and scored_logprobs[0] >= WHISPER_ECHO_MIN_FIRST_LOGPROB
        and min(scored_logprobs) >= WHISPER_ECHO_MIN_TOKEN_LOGPROB
    )


def _text_compression_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    return len(raw) / len(zlib.compress(raw))


def _transcribe_whisper_cuda_graph(runner, model, processor, input_features, language, prompt,
                                   context, max_new_tokens):
    prompt_list = []
    if prompt is not None:
        prompt_list = _sequence_1d(_prompt_1d(prompt))
        if prompt_list and runner.prev_sot_id is not None and prompt_list[0] != int(runner.prev_sot_id):
            prompt_list = [int(runner.prev_sot_id), *prompt_list]

    runner.encode(input_features)
    lang_id = runner.resolve_language_id(language)
    temperatures = (0.0,) if max_new_tokens <= WARMUP_TOKENS else WHISPER_FALLBACK_TEMPERATURES
    tokens, logprobs, text = [], [], ""
    for temp in temperatures:
        tokens, logprobs, no_speech_prob, lang_id = runner.decode_from_cached_encoder(
            lang_id, prompt_list, max_new_tokens, temperature=temp
        )
        avg_logprob = (sum(logprobs) / len(logprobs)) if logprobs else 0.0
        if (
            max_new_tokens > WARMUP_TOKENS
            and no_speech_prob > WHISPER_NO_SPEECH_THRESHOLD
            and avg_logprob < WHISPER_LOGPROB_THRESHOLD
        ):
            record_usage([[]], max_new_tokens)
            return ""
        text = processor.batch_decode([tokens], skip_special_tokens=True)[0]
        if max_new_tokens <= WARMUP_TOKENS:
            break
        if (
            _text_compression_ratio(text) <= WHISPER_COMPRESSION_RATIO_THRESHOLD
            and avg_logprob >= WHISPER_LOGPROB_THRESHOLD
        ):
            break

    record_usage([tokens], max_new_tokens)
    cleaned = clean_music_hallucinations(text)
    if not cleaned:
        return ""
    if prompt is not None:
        prompt_context = whisper_prompt_context(processor, prompt, context)
        if echoes_prompt(cleaned, prompt_context):
            if not _is_rescuable_prompt_echo(cleaned, prompt_context):
                return ""
            if not _logprobs_echo_is_confident(tokens, logprobs, model, processor):
                return ""
    return cleaned


def transcribe_whisper(model, processor, audio, language, device, prompt=None, context="",
                       max_new_tokens=WHISPER_MAX_NEW_TOKENS):
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to(device)
    inputs["input_features"] = inputs["input_features"].to(dtype=model.dtype)
    options = {}
    if prompt is not None:
        options["prompt_ids"] = prompt
        max_new_tokens = min(max_new_tokens, WHISPER_MAX_NEW_TOKENS - len(prompt))
    runner = getattr(model, "_koeha_cuda_runner", None) if device == "cuda" else None
    if runner is not None and runner.supports(inputs["input_features"], language):
        return _transcribe_whisper_cuda_graph(
            runner, model, processor, inputs["input_features"], language, prompt, context, max_new_tokens
        )
    generate_kwargs = {
        **inputs,
        "language": None if language == "auto" else language,
        "task": "transcribe",
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "condition_on_prev_tokens": False,
        **options,
    }
    generated = model.generate(**generate_kwargs)
    record_usage(generated, max_new_tokens)
    text = processor.batch_decode(generated, skip_special_tokens=True)[0]
    cleaned = clean_music_hallucinations(text)
    if not cleaned:
        return ""
    if prompt is not None:
        prompt_context = whisper_prompt_context(processor, prompt, context)
        if echoes_prompt(cleaned, prompt_context):
            if not _is_rescuable_prompt_echo(cleaned, prompt_context):
                return ""
            # Re-decode with scores only for eligible prompt matches so normal speech pays no extra pass
            # and USAGE stays strictly tied to the first-pass generated tokens.
            scored = model.generate(**generate_kwargs, return_dict_in_generate=True, output_scores=True)
            if not _scored_echo_is_confident(scored, model, processor):
                return ""
    return cleaned


COHERE_CRISP_GPU_ENV = {
    "CRISPASR_COHERE_V2_GRAPH_CACHE": "1",
    "CRISPASR_COHERE_V2_GQA_BROADCAST": "1",
    "CRISPASR_COHERE_V2_FUSED_GLU": "1",
    "CRISPASR_MEL_PROJECTION_PARALLEL": "1",
}
COHERE_CRISP_CPU_ENV = {
    "CRISPASR_MEL_PROJECTION_PARALLEL": "1",
}


def apply_cohere_crispasr_env(*, use_gpu=True, env=None):
    """Apply verified lossless CrispASR cohere_v2 performance flags without overriding explicit user env."""
    target = os.environ if env is None else env
    flags = COHERE_CRISP_GPU_ENV if use_gpu else COHERE_CRISP_CPU_ENV
    for key, value in flags.items():
        target.setdefault(key, value)
    return target


def _has_cohere_gguf(model_id, folder):
    return model_id.startswith("cohere-transcribe-2") and next(Path(folder).glob("*.gguf"), None) is not None


def _cuda_available_without_torch():
    """Probe NVIDIA CUDA driver directly so GGUF workers avoid importing PyTorch."""
    try:
        lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return False
        count = ctypes.c_int(0)
        return lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (OSError, AttributeError):
        return False


def load_cohere_crispasr(gguf_path, device):
    use_gpu = device == "cuda"
    apply_cohere_crispasr_env(use_gpu=use_gpu)
    import crispasr

    backend = crispasr.detect_backend_from_gguf(str(gguf_path)) or "cohere_v2"
    return crispasr.Session(str(gguf_path), backend=backend, use_gpu=use_gpu, flash_attn=use_gpu)


def transcribe_cohere_crispasr(session, audio, language):
    import numpy as np

    samples = np.asarray(audio, dtype=np.float32)
    if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-6:
        record_usage([])
        return ""
    segments = session.transcribe(samples, sample_rate=16000, language=None if language == "auto" else language)
    raw = "".join(seg.text for seg in segments)
    tokens = [tok for seg in segments for tok in getattr(seg, "tokens", ())]
    record_usage(tokens)
    return clean_music_hallucinations(raw)


def load_cohere_transcribe(folder, device):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    _configure_cuda_torch(torch, device)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device).eval()
    return model, processor


def transcribe_cohere_transcribe(model, processor, audio, language, device,
                                 transcript_mode="verbatim", max_new_tokens=128):
    import numpy as np

    samples = np.asarray(audio, dtype=np.float32)
    if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-6:
        record_usage([], max_new_tokens)
        return ""
    inputs = processor.apply_transcription_request(
        audio=samples,
        language=None if language == "auto" else language,
        transcript_mode=transcript_mode,
    )
    audio_chunk_index = inputs.pop("audio_chunk_index", None) if hasattr(inputs, "pop") else None
    inputs = inputs.to(device, dtype=model.dtype)
    generated = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        do_sample=False,
    )
    prompt_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
    answer = generated[:, prompt_len:] if prompt_len and getattr(generated, "ndim", 0) == 2 else generated
    record_usage(answer, max_new_tokens)
    decoded = processor.decode(generated, skip_special_tokens=True, audio_chunk_index=audio_chunk_index)
    raw = decoded[0] if isinstance(decoded, list) else decoded
    return clean_music_hallucinations(raw)


def load(model_id, folder, language, context, device, transcript_mode="verbatim"):
    """Load a model and return transcribe(audio, limit=None) -> text."""
    if model_id.startswith("cohere-transcribe-2"):
        gguf = next(Path(folder).glob("*.gguf"), None)
        if gguf is not None:
            session = load_cohere_crispasr(gguf, device)
            def transcribe(audio, limit=None):
                return transcribe_cohere_crispasr(session, audio, language)
            return transcribe
        model, processor = load_cohere_transcribe(folder, device)
        def transcribe(audio, limit=None):
            return transcribe_cohere_transcribe(
                model, processor, audio, language, device, transcript_mode, limit or 128
            )
        return transcribe
    if model_id.startswith("whisper-"):
        model, processor = load_whisper(folder, device)
        prompt = whisper_prompt(processor, context, device)
        prompt_context = whisper_prompt_context(processor, prompt, context)
        def transcribe(audio, limit=None):
            return transcribe_whisper(model, processor, audio, language, device, prompt, prompt_context,
                                      limit or WHISPER_MAX_NEW_TOKENS)
        return transcribe
    raise ValueError(f"Unsupported recognition model: {model_id}")


def _load_worker_vocal_separator(model_path: str, device: str):
    """Optionally load Kim Vocal 2 on PyTorch CUDA FP16 in the same process to share the CUDA context."""
    if not model_path or device != "cuda":
        return None
    try:
        src_root = str(Path(__file__).resolve().parents[2])
        if src_root not in sys.path:
            sys.path.insert(0, src_root)
        from koeha.audio.vocal_cuda import CudaVocalSeparator

        separator = CudaVocalSeparator(model_path, device="cuda")
        separator.warmup()
        return separator
    except Exception as error:
        print(f"Shared CUDA vocal separator unavailable; falling back to host separator: {error}", file=sys.stderr)
        return None


def main():
    import numpy as np
    started = time.perf_counter()
    model_id, folder, language = sys.argv[1:4]
    context = sys.argv[4] if len(sys.argv) > 4 else ""
    transcript_mode = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else "verbatim"
    vocal_model = os.environ.get("KOEHA_VOCAL_MODEL", "")
    is_cohere_gguf = _has_cohere_gguf(model_id, folder)
    if is_cohere_gguf:
        device = "cuda" if _cuda_available_without_torch() else "cpu"
        inference_ctx = contextlib.nullcontext
    else:
        import torch
        torch.set_num_threads(4)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inference_ctx = torch.inference_mode

    t_load_start = time.perf_counter()
    transcribe = load(model_id, folder, language, context, device, transcript_mode)
    t_load_end = time.perf_counter()
    # One pass prepares CUDA kernels and cached graphs now, so the first sentence is not stalled.
    # Cohere skips digital silence (< 1e-6), so warm it up with a faint non-zero tone.
    warmup_audio = (
        np.full(8000, 1e-3, dtype=np.float32)
        if model_id.startswith("cohere-transcribe-2")
        else np.zeros(16000, dtype=np.float32)
    )
    with inference_ctx():
        transcribe(warmup_audio, WARMUP_TOKENS)
    t_warmup_end = time.perf_counter()

    # Load and warm up Kim Vocal 2 synchronously before reporting ready so PyTorch/cuDNN DLL
    # loading and kernel init never contend with live ggml-cuda ASR decodes in the same process.
    vocal_separator = None
    if vocal_model and device == "cuda":
        send({"status": "Loading vocal separator (Kim Vocal 2)"})
        vocal_separator = _load_worker_vocal_separator(vocal_model, device)
    vocal_gpu = vocal_separator is not None
    vocal_time = time.perf_counter() - t_warmup_end

    print(
        f"[startup] asr_load={t_load_end - t_load_start:.2f}s "
        f"asr_warmup={t_warmup_end - t_load_end:.2f}s "
        f"vocal_load={vocal_time:.2f}s "
        f"total={time.perf_counter() - started:.2f}s",
        file=sys.stderr,
        flush=True,
    )
    send({"ready": True, "device": device, "vocal_gpu": vocal_gpu})
    for line in sys.stdin:
        try:
            payload = json.loads(line)
            pcm = base64.b64decode(payload["pcm"])
            if payload.get("op") == "separate":
                if vocal_separator is None:
                    raise RuntimeError("Worker vocal separator is not loaded")
                separated = vocal_separator.separate(pcm)
                send({"pcm": base64.b64encode(separated).decode("ascii")})
                continue
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            USAGE.clear()
            began = time.perf_counter()
            if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-6:
                text = ""
            else:
                with inference_ctx():
                    text = transcribe(audio)
            send({"text": text.strip(), "seconds": round(time.perf_counter() - began, 4), **USAGE})
        except Exception as error:
            send({"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    try:
        with contextlib.redirect_stdout(sys.stderr):
            main()
    except Exception as error:
        send({"error": f"{type(error).__name__}: {error}"})
        raise
