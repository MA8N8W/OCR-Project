import json
import re
import urllib.error
import urllib.request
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


STALL_TIMEOUT = 120


def chat_translate(
    base_url: str, api_key: str, model: str, system_prompt: str, text: str,
    track=None, is_cancelled=None,
) -> str:
    """Stream a completion so a stalled or halted model is noticed within STALL_TIMEOUT."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0,
        "stream": True,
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
    try:
        with urllib.request.urlopen(request, timeout=STALL_TIMEOUT) as response:
            if track:
                track(response)
            for raw in response:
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
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.reason}") from error
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as error:
        if is_cancelled and is_cancelled():
            raise TranslationCancelled() from error
        raise RuntimeError(
            f"The model provider stopped responding or the model was halted: {error}"
        ) from error
    finally:
        if track:
            track(None)
    if is_cancelled and is_cancelled():
        raise TranslationCancelled()
    if not finished:
        raise RuntimeError("The model stopped before finishing the response (was it halted?).")
    reply = re.sub(r"<think>.*?</think>", "", "".join(parts), flags=re.DOTALL)
    return reply.strip()


def translate_with_function(document: DoclingDocument, translate_text) -> DoclingDocument:
    result = deepcopy(document)
    cache = {}

    def convert(text):
        if not text or not text.strip():
            return text
        if text not in cache:
            cache[text] = translate_text(text)
        return cache[text]

    for item in result.texts:
        if isinstance(item, (CodeItem, FormulaItem)):
            continue
        item.text = convert(item.text)
        item.orig = item.text
        item.prov = []
    for table in result.tables:
        for cell in table.data.table_cells:
            if isinstance(cell, RichTableCell):
                referenced = cell.ref.resolve(result)
                if isinstance(referenced, TextItem):
                    cell.text = referenced.text
                else:
                    cell.text = convert(cell.text)
            else:
                cell.text = convert(cell.text)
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
        model: str, system_prompt: str,
    ):
        super().__init__()
        self.input_json = Path(input_json)
        self.output_json = Path(output_json)
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.system_prompt = system_prompt
        self._cancelled = False
        self._response = None

    def cancel(self):
        self._cancelled = True
        response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def _track(self, response):
        self._response = response

    def run(self):
        try:
            document = DoclingDocument.load_from_json(self.input_json)
            translated = translate_with_function(
                document,
                lambda text: chat_translate(
                    self.base_url, self.api_key, self.model, self.system_prompt, text,
                    self._track, lambda: self._cancelled,
                ),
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
