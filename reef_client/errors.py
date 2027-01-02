"""The errors of a call that Reef refuses, shared by every module that talks to Reef."""

from __future__ import annotations

import json
import re
import sys

#: The text body ``"<code>: <message>"`` of some refusals. Each code of Reef in this form has two or more words, so a
#: message that starts with one word and a colon, such as ``"tree: ..."``, names no code.
CODED_TEXT = re.compile(r"([a-z][a-z0-9]*(?:_[a-z0-9]+)+): (.*)", re.DOTALL)


class ReefClientError(RuntimeError):
    """The service answered with a status of 400 or more, or with a body that is not JSON where Reef answers JSON
    (``status`` is then 200).

    Values: ``status`` is the HTTP status and ``body`` the body as text. ``content_type`` is the bare mime type
    (parameters like charset stripped), mirroring aiohttp's ``.content_type``, or None when the answer names none.

    ``code`` is the machine-readable name of the refusal, such as ``model_not_ready``, or None when the body names
    none. ``message`` is the text for a person: the message in the body, else the whole body. Act on ``code``, since
    the message can change. ``retryable`` says whether the same request can pass later unchanged, and ``request_id``
    is the ID that Reef logs with the refusal. ``retry_after_s`` is the wait that the answer asks for in its
    ``Retry-After``, in seconds, or None when it asks for none.

    Reef answers ``{"error": {"code", "message", "retryable", "details"}, "request_id"}``. ``retryable`` and
    ``request_id`` are None for the other bodies: those of the model routes and of an older Reef, which are plain text,
    ``"<code>: <message>"``, ``{"error": {"message", "code"}}``, ``{"error": {"type", "message"}}``, whose ``type`` is
    the ``code`` here, and ``{"error": "<message>"}``.
    """

    def __init__(
        self, status: int, body: str, content_type: str | None = None, retry_after_s: float | None = None
    ) -> None:
        super().__init__(f"Reef service returned {status}: {body[:400]}")
        self.status = status
        self.body = body
        self.content_type = content_type.split(";")[0].strip() if content_type else None
        self.retry_after_s = retry_after_s
        self.code: str | None = None
        self.message = body
        self.retryable: bool | None = None
        self.request_id: str | None = None
        self._read_body()

    def _read_body(self) -> None:
        """Set ``code``, ``message``, ``retryable`` and ``request_id`` from ``body``."""
        try:
            answer = json.loads(self.body)
        except (ValueError, RecursionError):  # not JSON, or nested too deep
            coded = CODED_TEXT.fullmatch(self.body)
            if coded is not None:
                self.code, self.message = coded.groups()
            return
        error = answer.get("error") if isinstance(answer, dict) else None
        if isinstance(error, str):
            self.message = error
        if not isinstance(error, dict):
            return
        # A model provider can give a null or numeric code beside its type.
        self.code = next((name for name in (error.get("code"), error.get("type")) if isinstance(name, str)), None)
        if isinstance(error.get("message"), str):
            self.message = error["message"]
        if isinstance(error.get("retryable"), bool):
            self.retryable = error["retryable"]
        if isinstance(answer.get("request_id"), str):
            self.request_id = answer["request_id"]


#: The statuses of an answer that says nothing about the request: the service, or what stands before it, could not
#: answer now.
TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


def is_transient(error: BaseException) -> bool:
    """Whether the same read can pass a moment later: the connection failed or was cut, or the answer has one of
    ``TRANSIENT_STATUSES``. A refusal that Reef itself marks goes by its ``retryable``."""
    if isinstance(error, ReefClientError):
        if error.retryable is not None:
            return error.retryable
        return error.status in TRANSIENT_STATUSES
    if isinstance(error, OSError):  # ``urllib``'s own error, a refused or reset connection, a timeout
        return True
    # ``http.client``'s own error, from another reader than this package, whose errors are ``URLError``s. It is loaded
    # once a request was sent, and not before.
    client = sys.modules.get("http.client")
    return client is not None and isinstance(error, client.HTTPException)


class ReportCheckError(ReefClientError):
    """A report that the scenario's ``report_schema`` refuses, found before the client sends it.

    ``status`` is 400, the status of the same refusal from Reef, so one ``except ReefClientError`` handles both.
    The message names the field path as Reef does, such as ``metadata.passed is required``.
    """

    def __init__(self, message: str) -> None:
        super().__init__(400, message, "text/plain")
        self.args = (message,)


__all__ = ["CODED_TEXT", "TRANSIENT_STATUSES", "ReefClientError", "ReportCheckError", "is_transient"]
