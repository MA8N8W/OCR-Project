import unittest
from unittest.mock import patch

import llm_translation


class TranslationRequestTests(unittest.TestCase):
    def test_slow_initial_response_can_finish(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def __iter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"content":"Translated"},"finish_reason":null}]}\n',
                    b'data: [DONE]\n',
                ])

        def slow_provider(request, timeout):
            if timeout <= 120:
                raise TimeoutError("timed out")
            return Response()

        with patch("llm_translation.urllib.request.urlopen", side_effect=slow_provider):
            result = llm_translation.chat_translate(
                "http://localhost:11434/v1", "", "model", "prompt", "text"
            )
        self.assertEqual(result, "Translated")

    def test_stalled_response_reports_error(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def __iter__(self):
                raise TimeoutError("timed out")

        with patch("llm_translation.urllib.request.urlopen", return_value=Response()):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                llm_translation.chat_translate(
                    "http://localhost:11434/v1", "", "model", "prompt", "text"
                )


if __name__ == "__main__":
    unittest.main()
