import json
import re
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

from docling_core.types.doc import CodeItem, DoclingDocument, FormulaItem, RichTableCell, TextItem
from PyQt6.QtCore import QThread, pyqtSignal

DEFAULT_BASE_URL = "http://localhost:11434/v1"

DEFAULT_SYSTEM_PROMPT = (
    "You are a professional translator. Translate the text provided by the user"
    "{source_clause} into {target_language}. "
    "Preserve the meaning, tone, numbers, names and formatting. "
    "Reply with the translation only, without explanations or quotation marks."
)

STALL_TIMEOUT = 1800
MAX_CONCURRENT_REQUESTS = 4
BATCH_SIZE = 25


def build_system_prompt(source_language: str, target_language: str, custom_prompt: str = "") -> str:
    source_language = source_language.strip()
    target_language = target_language.strip()
    if custom_prompt.strip():
        return (
            custom_prompt.strip()
            .replace("{source_language}", source_language)
            .replace("{target_language}", target_language)
        )
    return DEFAULT_SYSTEM_PROMPT.format(
        source_clause=f" from {source_language}" if source_language else "",
        target_language=target_language or "the requested language",
    )


def default_prompt_placeholder() -> str:
    return DEFAULT_SYSTEM_PROMPT.format(
        source_clause=" from {source_language}", target_language="{target_language}"
    )


def _request(url: str, api_key: str, payload: dict | None = None, timeout: float = 600):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.reason}") from error
    except (urllib.error.URLError, OSError) as error:
        raise RuntimeError(f"Could not reach the model provider: {error}") from error


def list_models(base_url: str, api_key: str = "") -> list[str]:
    data = _request(base_url.rstrip("/") + "/models", api_key, timeout=10)
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise RuntimeError("Unexpected response from the model provider.")
    return sorted(entry["id"] for entry in entries if isinstance(entry, dict) and "id" in entry)


class TranslationCancelled(Exception):
    pass


def chat_translate(
    base_url: str, api_key: str, model: str, system_prompt: str, text: str,
    register_response=None, unregister_response=None, is_cancelled=None, thinking: bool = False,
) -> str:
    if is_cancelled and is_cancelled():
        raise TranslationCancelled()

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0,
        "stream": True,
        # "think" is read by Ollama; "reasoning_effort" by its OpenAI-compatible endpoint.
        "think": thinking,
        "reasoning_effort": "medium" if thinking else "none",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"), headers=headers,
    )
    parts = []
    finished = False
    active_resp = None
    try:
        with urllib.request.urlopen(request, timeout=STALL_TIMEOUT) as response:
            active_resp = response
            if register_response:
                register_response(response)
            for raw in response:
                if is_cancelled and is_cancelled():
                    raise TranslationCancelled()
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    finished = True
                    break
                choice = json.loads(body)["choices"][0]
                parts.append((choice.get("delta") or {}).get("content") or "")
                if choice.get("finish_reason"):
                    finished = True
    except TranslationCancelled:
        raise
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.reason}") from error
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as error:
        if is_cancelled and is_cancelled():
            raise TranslationCancelled() from error
        raise RuntimeError(f"The model provider stopped responding or the model was halted: {error}") from error
    finally:
        if active_resp and unregister_response:
            unregister_response(active_resp)

    if is_cancelled and is_cancelled():
        raise TranslationCancelled()
    if not finished:
        raise RuntimeError("The model stopped before finishing the response (was it halted?).")
    reply = re.sub(r"<think>.*?</think>", "", "".join(parts), flags=re.DOTALL)
    return reply.strip()


def _translate_batch(batch: list[str], translate_text) -> dict[str, str]:
    """Több szöveget egyszerre, JSON tömbként fordít le; hiba esetén visszaesik egyenkénti fordításra."""
    if len(batch) == 1:
        return {batch[0]: translate_text(batch[0])}

    batch_instruction = (
        "Input is a JSON array of strings. Translate each element individually and return ONLY a valid JSON array "
        "of translated strings in the exact same order and length. Do not add markdown fences or explanations.\n\n"
        + json.dumps(batch, ensure_ascii=False)
    )
    raw_reply = translate_text(batch_instruction)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_reply.strip(), flags=re.IGNORECASE)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list) and len(parsed) == len(batch) and all(isinstance(x, str) for x in parsed):
            return dict(zip(batch, parsed))
    except json.JSONDecodeError:
        pass

    # Fallback: ha a kisebb modell elrontaná a JSON formátumot, biztonságosan lefordítja egyesével
    return {t: translate_text(t) for t in batch}


def translate_with_function(
    document: DoclingDocument, translate_text, max_workers: int = MAX_CONCURRENT_REQUESTS, is_cancelled=None
) -> DoclingDocument:
    result = deepcopy(document)

    unique_texts = []
    seen = set()
    for item in result.texts:
        if not isinstance(item, (CodeItem, FormulaItem)) and item.text and item.text.strip() and item.text not in seen:
            seen.add(item.text)
            unique_texts.append(item.text)

    for table in result.tables:
        for cell in table.data.table_cells:
            if isinstance(cell, RichTableCell):
                referenced = cell.ref.resolve(result)
                if not isinstance(referenced, TextItem) and cell.text and cell.text.strip() and cell.text not in seen:
                    seen.add(cell.text)
                    unique_texts.append(cell.text)
            elif cell.text and cell.text.strip() and cell.text not in seen:
                seen.add(cell.text)
                unique_texts.append(cell.text)

    batches = [unique_texts[i : i + BATCH_SIZE] for i in range(0, len(unique_texts), BATCH_SIZE)]
    cache = {}

    if batches:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_translate_batch, b, translate_text) for b in batches]
            for future in as_completed(futures):
                if is_cancelled and is_cancelled():
                    for f in futures:
                        f.cancel()
                    raise TranslationCancelled()
                cache.update(future.result())

    for item in result.texts:
        if isinstance(item, (CodeItem, FormulaItem)):
            continue
        if item.text in cache:
            item.text = cache[item.text]
            item.orig = item.text
            item.prov = []

    for table in result.tables:
        for cell in table.data.table_cells:
            if isinstance(cell, RichTableCell):
                referenced = cell.ref.resolve(result)
                if isinstance(referenced, TextItem):
                    cell.text = referenced.text
                elif cell.text in cache:
                    cell.text = cache[cell.text]
            elif cell.text in cache:
                cell.text = cache[cell.text]

    return result


class ModelListWorker(QThread):
    completed = pyqtSignal(bool, object)

    def __init__(self, base_url: str, api_key: str):
        super().__init__()
        self.base_url = base_url
        self.api_key = api_key

    def run(self):
        try:
            models = list_models(self.base_url, self.api_key)
        except Exception as error:
            self.completed.emit(False, str(error))
        else:
            self.completed.emit(True, models)


class TranslationWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(
        self, input_json: Path, output_json: Path, base_url: str, api_key: str,
        model: str, system_prompt: str, thinking: bool = False,
    ):
        super().__init__()
        self.thinking = thinking
        self.input_json = Path(input_json)
        self.output_json = Path(output_json)
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.system_prompt = system_prompt
        self._cancelled = False
        self._lock = threading.Lock()
        self._active_responses = set()

    def cancel(self):
        self._cancelled = True
        with self._lock:
            responses = list(self._active_responses)
        for resp in responses:
            try:
                resp.close()
            except Exception:
                pass
    def _register_response(self, response):
        with self._lock:
            self._active_responses.add(response)

    def _unregister_response(self, response):
        with self._lock:
            self._active_responses.discard(response)

    def run(self):
        try:
            document = DoclingDocument.load_from_json(self.input_json)
            translated = translate_with_function(
                document,
                lambda text: chat_translate(
                    self.base_url, self.api_key, self.model, self.system_prompt, text,
                    self._register_response, self._unregister_response, lambda: self._cancelled,
                    self.thinking,
                ),
                max_workers=MAX_CONCURRENT_REQUESTS,
                is_cancelled=lambda: self._cancelled,
            )
            translated.save_as_json(self.output_json)
        except TranslationCancelled:
            self.output_json.unlink(missing_ok=True)
            self.completed.emit(False, "Translation cancelled.")
        except Exception as error:
            self.output_json.unlink(missing_ok=True)
            self.completed.emit(False, str(error))
        else:
            self.completed.emit(True, str(self.output_json))
