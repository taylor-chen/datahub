"""Logging filter that masks registered secrets in log records and streams.

Coverage invariant: every record reaches a handler either through a logger
(all attachment routes — addHandler, basicConfig(force=True), dictConfig —
call Logger.addHandler) or through a nested delivery like QueueListener's
handlers or MemoryHandler.target, and in the nested case the outer handler
is logger-attached, carries the filter, and masks before enqueue/buffering.
Known residuals: direct handler.handle(record) on a never-attached handler;
logger.handlers.append(h) bypassing addHandler (both partially mitigated by
the re-scan every install performs).
"""

import io
import logging
import re
import sys
import threading
import uuid
from typing import Any, Dict, List, Optional, TextIO, Tuple

from datahub.masking.constants import REDACTED_FORMAT
from datahub.masking.logging_utils import get_masking_safe_logger
from datahub.masking.secret_registry import SecretRegistry, is_masking_enabled

logger = get_masking_safe_logger(__name__)

REDACTED_MASKING_NAMESPACE = "datahub.masking."
MASKING_ERROR_MESSAGE = "[MASKING_ERROR - OUTPUT_SUPPRESSED_FOR_SECURITY]"

# Idempotency token stamped onto records after masking. A random string
# (not object()) so structured formatters that serialize record.__dict__ emit
# a valid line; compared by value so the guard survives cross-thread
# QueueHandler/QueueListener within a process. Randomness prevents forging
# extra={'_datahub_masked': ...} to disable masking for a record.
_MASKED = f"_datahub_masked_{uuid.uuid4().hex}"

_TRUNCATION_MARKER_RE = re.compile(r"\n\.\.\. \[\d+ bytes truncated for performance\]$")

# LogRecord standard attributes. Extras (extra={...}) are everything not in
# this set; we mask those recursively. _datahub_masked is included so the
# extras loop skips the idempotency token.
_STANDARD_RECORD_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "process",
        "processName",
        "taskName",
        "message",
        "asctime",
        "_datahub_masked",
    }
)

# The single installed filter instance. The addHandler wrap reads this; when
# None (disarmed) the wrap is inert.
_installed_filter: Optional["SecretMaskingFilter"] = None

# Whether the addHandler wrap has been installed. Installed once at first
# install_masking_filter call and never removed.
_addhandler_wrap_installed = False
_original_add_handler = logging.Logger.addHandler


def _is_masking_namespace_name(name: str) -> bool:
    """True for loggers in the masking framework's own namespace."""
    return name == "datahub.masking" or name.startswith(REDACTED_MASKING_NAMESPACE)


def _patched_add_handler(self: logging.Logger, hdlr: logging.Handler) -> None:
    # Call the original first so the handler is attached even if masking
    # is not armed; then attach the shared filter if it is.
    _original_add_handler(self, hdlr)
    f = _installed_filter
    if f is not None and f not in hdlr.filters:
        hdlr.addFilter(f)


def _install_addhandler_wrap() -> None:
    """Install the Logger.addHandler wrap once. Idempotent."""
    global _addhandler_wrap_installed
    if _addhandler_wrap_installed:
        return
    logging.Logger.addHandler = _patched_add_handler  # type: ignore[assignment]
    _addhandler_wrap_installed = True


class SecretMaskingFilter(logging.Filter):
    """Logging filter that masks secrets in log records."""

    def __init__(
        self,
        secret_registry: Optional[SecretRegistry] = None,
        max_message_size: int = 5000,
    ) -> None:
        super().__init__()
        self._registry = secret_registry or SecretRegistry.get_instance()
        self._max_message_size = max_message_size
        self._pattern_lock = threading.Lock()
        self._pattern: Optional[re.Pattern] = None
        self._replacements: Dict[str, str] = {}
        self._last_version: int = 0
        # max(longest expanded value, longest exact marker). The marker term
        # stays even after markers are deduped per name; dropping it would
        # narrow the pre-cut and let a cut land inside a marker.
        self._longest_pattern_length: int = 0
        self._rebuild_warned = False

    # --- Pattern cache ----------------------------------------------------

    def _build_pattern(
        self, expanded: Dict[str, str]
    ) -> Tuple[re.Pattern, Dict[str, str], int]:
        """Compile the masking pattern from expanded keys -> names.

        Ordering is load-bearing: marker alternatives first, then values
        longest-first, then the generic marker fallback. With first-match
        alternation, a short secret that is a prefix of a longer one would
        win at the same position if listed first, leaking the longer secret's
        tail. Markers first makes mask_text idempotent on already-masked text
        (the marker alternative wins and passes through untouched). The
        generic fallback protects dropped-execution markers whose names are
        gone from the registry.
        """
        # Per-name markers (deduplicated): expanded keys share a name, so
        # per-key markers would multiply the alternation ~4x for nothing.
        names = list(dict.fromkeys(expanded.values()))
        marker_alts = [
            f"(?P<m{i}>{re.escape(REDACTED_FORMAT.format(name=n))})"
            for i, n in enumerate(names)
        ]
        # Value alternatives longest-first; re.escape ensures metacharacters
        # are matched literally.
        sorted_items = sorted(expanded.items(), key=lambda x: len(x[0]), reverse=True)
        value_alts = [
            f"(?P<v{i}>{re.escape(v)})" for i, (v, _) in enumerate(sorted_items)
        ]
        generic = [r"(?P<g>\*\*\*REDACTED:[^*]{0,256}?\*\*\*)"]
        pattern_str = "|".join(marker_alts + value_alts + generic)
        new_pattern = re.compile(pattern_str)
        new_replacements = {v: n for v, n in sorted_items}
        longest_value = len(sorted_items[0][0]) if sorted_items else 0
        longest_marker = max(
            (len(REDACTED_FORMAT.format(name=n)) for n in names),
            default=0,
        )
        new_longest = max(longest_value, longest_marker)
        return new_pattern, new_replacements, new_longest

    def _get_pattern(
        self,
    ) -> Tuple[Optional[re.Pattern], Dict[str, str], int, bool]:
        """Return (pattern, replacements, longest, ok).

        ``ok`` is False only when secrets exist but no pattern was ever built
        and the latest rebuild attempt failed — the caller must return
        MASKING_ERROR_MESSAGE in that case. When the registry is empty,
        ``pattern`` is None and ``ok`` is True (return text unchanged).
        """
        version = self._registry.get_version()
        with self._pattern_lock:
            if version == self._last_version:
                return (
                    self._pattern,
                    self._replacements,
                    self._longest_pattern_length,
                    True,
                )
        # Stale: snapshot and rebuild outside the lock.
        snap_version, expanded = self._registry.snapshot()
        if not expanded:
            with self._pattern_lock:
                self._pattern = None
                self._replacements = {}
                self._longest_pattern_length = 0
                self._last_version = snap_version
                self._rebuild_warned = False
            return None, {}, 0, True
        try:
            new_pattern, new_replacements, new_longest = self._build_pattern(expanded)
        except Exception as e:
            # Keep previous pattern if we have one; log once.
            with self._pattern_lock:
                if self._pattern is not None:
                    if not self._rebuild_warned:
                        logger.warning(
                            "Masking pattern rebuild failed; keeping previous "
                            "pattern: %r",
                            e,
                        )
                        self._rebuild_warned = True
                    return (
                        self._pattern,
                        self._replacements,
                        self._longest_pattern_length,
                        True,
                    )
                # No previous pattern while secrets exist: fail closed.
                logger.critical(
                    "Masking pattern rebuild failed with no previous pattern "
                    "while secrets exist; returning MASKING_ERROR_MESSAGE: %r",
                    e,
                )
                return None, {}, 0, False
        with self._pattern_lock:
            self._pattern = new_pattern
            self._replacements = new_replacements
            self._longest_pattern_length = new_longest
            self._last_version = snap_version
            self._rebuild_warned = False
        return new_pattern, new_replacements, new_longest, True

    # --- Masking ----------------------------------------------------------

    def mask_text(
        self,
        text: str,
        pre_truncate_budget: Optional[int] = None,
    ) -> str:
        """Mask secrets in ``text``. Idempotent on already-masked text.

        When ``pre_truncate_budget`` is provided and the pattern has secrets,
        the input is pre-truncated to ``budget + longest_pattern_length``
        under the same version snapshot so a cut can never sever a secret.
        Returns the text unchanged when the registry is empty; returns
        MASKING_ERROR_MESSAGE when secrets exist but no pattern was ever
        built and the rebuild failed.
        """
        if not isinstance(text, str) or not text:
            return text
        pattern, replacements, longest, ok = self._get_pattern()
        if not ok:
            return MASKING_ERROR_MESSAGE
        if pattern is None:
            return text
        if (
            pre_truncate_budget is not None
            and longest > 0
            and len(text) > pre_truncate_budget + longest
        ):
            text = text[: pre_truncate_budget + longest]
        try:

            def replace_with_variable_name(match: re.Match) -> str:
                # Dispatch on which alternative won (lastgroup), not the
                # matched text: a marker-shaped value is the same string as
                # its marker, so text-based dispatch would oscillate.
                last = match.lastgroup
                if last is not None and not last.startswith("v"):
                    return match.group(0)
                return REDACTED_FORMAT.format(
                    name=replacements.get(match.group(0), "UNKNOWN")
                )

            return pattern.sub(replace_with_variable_name, text)
        except Exception:
            return MASKING_ERROR_MESSAGE

    _MAX_EXTRA_DEPTH = 10

    def _mask_value_recursive(
        self, value: Any, _depth: int = 0, _seen: Optional[set] = None
    ) -> Any:
        """Recursively mask string leaves in a container value.

        Containers are copied, not mutated in place. A depth cap and cycle
        guard bound the recursion; beyond them a placeholder is returned
        (never the raw subtree). Containers rebuild with their own type; if
        reconstruction raises, the container becomes MASKING_ERROR_MESSAGE.
        """
        if _depth >= self._MAX_EXTRA_DEPTH:
            return "<not masked: depth limit>"
        if isinstance(value, str):
            return self.mask_text(value)
        if isinstance(value, dict):
            if _seen is None:
                _seen = set()
            if id(value) in _seen:
                return "<not masked: cycle>"
            _seen.add(id(value))
            try:
                return {
                    k: self._mask_value_recursive(v, _depth + 1, _seen)
                    for k, v in value.items()
                }
            finally:
                _seen.discard(id(value))
        if isinstance(value, (list, tuple, set, frozenset)):
            if _seen is None:
                _seen = set()
            if id(value) in _seen:
                return "<not masked: cycle>"
            _seen.add(id(value))
            try:
                masked = [
                    self._mask_value_recursive(v, _depth + 1, _seen) for v in value
                ]
            finally:
                _seen.discard(id(value))
            try:
                return type(value)(masked)
            except Exception:
                return MASKING_ERROR_MESSAGE
        return value

    def _mask_args(self, args: Any) -> Any:
        """Mask secrets in log arguments, recursing into nested containers."""
        if not args:
            return args
        try:
            return self._mask_value_recursive(args)
        except Exception:
            return (MASKING_ERROR_MESSAGE,)

    def _materialize_exc_text(self, exc_info: Tuple) -> Optional[str]:
        """Materialize traceback text from exc_info for masking.

        exc_info itself is left untouched so handler-based error reporters
        (Sentry, Datadog) keep the real exception with its chain and
        traceback. Returns the formatted traceback text, or a sentinel on
        failure.
        """
        if not exc_info:
            return None
        try:
            return logging.Formatter().formatException(exc_info)
        except Exception as e:
            logger.error("Failed to materialize exception traceback: %r", e)
            return MASKING_ERROR_MESSAGE

    def _truncate_message(
        self, message: str, original_len: Optional[int] = None
    ) -> str:
        """Truncate large messages after masking. Idempotent via suffix marker.

        ``original_len`` is the pre-truncation length; the byte count in the
        marker reflects the original overrun. Clamped to 0 since masking can
        expand the text (a 3-char secret becomes a longer marker).
        """
        if not isinstance(message, str):
            return message
        if len(message) <= self._max_message_size:
            return message
        if _TRUNCATION_MARKER_RE.search(message):
            return message
        base_len = original_len if original_len is not None else len(message)
        truncated_bytes = max(0, base_len - self._max_message_size)
        return (
            f"{message[: self._max_message_size]}\n"
            f"... [{truncated_bytes} bytes truncated for performance]"
        )

    def _mask_record_msg(self, record: logging.LogRecord) -> None:
        """Mask record.msg regardless of type."""
        if isinstance(record.msg, str):
            if record.args:
                # Format string: mask but skip truncation — truncating a
                # format string can sever a %s placeholder.
                record.msg = self.mask_text(record.msg)
            else:
                original_len = len(record.msg)
                record.msg = self.mask_text(
                    record.msg, pre_truncate_budget=self._max_message_size
                )
                record.msg = self._truncate_message(
                    record.msg, original_len=original_len
                )
        elif isinstance(record.msg, (dict, list, tuple, set, frozenset)):
            record.msg = self._mask_value_recursive(record.msg)
        elif record.msg is not None:
            plain = str(record.msg)
            masked = self.mask_text(plain)
            if masked != plain:
                record.msg = masked

    def _mask_extras(self, record: logging.LogRecord) -> None:
        """Mask non-standard record attributes (extra={...}) per field.

        One field that raises becomes MASKING_ERROR_MESSAGE while the rest
        are still masked. The caller's containers are not mutated in place —
        masked copies are assigned.
        """
        for key, value in list(record.__dict__.items()):
            if key in _STANDARD_RECORD_ATTRS:
                continue
            if isinstance(value, (str, dict, list, tuple, set, frozenset)):
                try:
                    record.__dict__[key] = self._mask_value_recursive(value)
                except Exception:
                    record.__dict__[key] = MASKING_ERROR_MESSAGE

    def filter(self, record: logging.LogRecord) -> bool:
        """Mask secrets in a log record. Always returns True.

        Fail-closed per field: each step runs in its own try; a field that
        raises is substituted with MASKING_ERROR_MESSAGE and the next step
        still runs. The idempotency sentinel is set in finally so it guards
        the failure path. An outer boundary catches anything that escapes the
        per-step tries and substitutes MASKING_ERROR_MESSAGE for the whole
        record.
        """
        if _is_masking_namespace_name(record.name):
            return True
        if getattr(record, "_datahub_masked", None) == _MASKED:
            return True
        if not is_masking_enabled():
            return True
        try:
            try:
                self._mask_record_msg(record)
            except Exception:
                record.msg = MASKING_ERROR_MESSAGE
            try:
                if record.args:
                    record.args = self._mask_args(record.args)
            except Exception:
                record.args = (MASKING_ERROR_MESSAGE,)
            try:
                if hasattr(record, "message") and record.message:
                    record.message = self.mask_text(record.message)
            except Exception:
                record.message = MASKING_ERROR_MESSAGE
            try:
                if record.exc_info and not record.exc_text:
                    record.exc_text = self._materialize_exc_text(record.exc_info)
            except Exception:
                record.exc_text = MASKING_ERROR_MESSAGE
            try:
                if record.exc_text:
                    record.exc_text = self.mask_text(
                        record.exc_text,
                        pre_truncate_budget=2 * self._max_message_size,
                    )
            except Exception:
                record.exc_text = MASKING_ERROR_MESSAGE
            try:
                if hasattr(record, "stack_info") and record.stack_info:
                    record.stack_info = self.mask_text(record.stack_info)
            except Exception:
                record.stack_info = MASKING_ERROR_MESSAGE
            try:
                self._mask_extras(record)
            except Exception:
                # _mask_extras already masks per-field; reaching here means
                # the whole loop raised. Substitute a marker key to fail
                # closed without leaving extras unmasked.
                record.__dict__["_masking_error"] = MASKING_ERROR_MESSAGE
        except Exception:
            # Outer boundary: never let masking break logging. Clearing
            # exc_info here is deliberate — on the failure path nothing
            # guarantees it was masked.
            record.msg = MASKING_ERROR_MESSAGE
            record.args = ()
            record.exc_info = None
            record.exc_text = None
        finally:
            record._datahub_masked = _MASKED
        return True


class StreamMaskingWrapper:
    """Wraps stdout/stderr to mask secrets in raw writes."""

    def __init__(
        self, original_stream: TextIO, masking_filter: "SecretMaskingFilter"
    ) -> None:
        self._original = original_stream
        self._filter = masking_filter

    def write(self, text: str) -> int:
        """Write text with secrets masked. On any masking failure, write
        MASKING_ERROR_MESSAGE rather than the raw unmasked text (fail-closed)."""
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        try:
            masked = self._filter.mask_text(text)
            self._original.write(masked)
            return len(masked)
        except TypeError:
            raise
        except Exception:
            try:
                self._original.write(MASKING_ERROR_MESSAGE + "\n")
                return len(MASKING_ERROR_MESSAGE) + 1
            except Exception:
                return 0

    def flush(self) -> None:
        try:
            if hasattr(self._original, "flush"):
                self._original.flush()
        except Exception:
            pass

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


def _is_real_stream(stream: object) -> bool:
    """True if stream is a real OS-backed stream safe to wrap.

    Celery's LoggingProxy defines no fileno, so this guard refuses to wrap it
    (wrapping a proxy would re-enter logging and silently drop writes). Under
    a proxy, raw writes become log records and flow through handlers that
    carry the masking filter.
    """
    try:
        stream.fileno()  # type: ignore[attr-defined]
        return True
    except (io.UnsupportedOperation, OSError, ValueError, AttributeError):
        return False


def _all_logger_handler_pairs() -> List[Tuple[logging.Logger, logging.Handler]]:
    """Snapshot (logger, handler) pairs for the root logger and every
    named logger. PlaceHolder entries in loggerDict are skipped."""
    root = logging.getLogger()
    pairs: List[Tuple[logging.Logger, logging.Handler]] = [
        (root, h) for h in list(root.handlers)
    ]
    for _name, obj in list(logging.root.manager.loggerDict.items()):
        if isinstance(obj, logging.Logger):
            for h in list(obj.handlers):
                pairs.append((obj, h))
    return pairs


def _attach_filter_to_handlers(masking_filter: "SecretMaskingFilter") -> None:
    """Attach the shared filter to every handler on every logger, skipping
    handlers in the masking namespace and handlers that already carry this
    filter instance (identity check, not isinstance)."""
    added = 0
    for log, handler in _all_logger_handler_pairs():
        if _is_masking_namespace_name(log.name):
            continue
        if masking_filter in handler.filters:
            continue
        handler.addFilter(masking_filter)
        added += 1
    if added:
        logger.debug("Attached SecretMaskingFilter to %d handler(s)", added)


def _wrap_std_streams(masking_filter: "SecretMaskingFilter") -> None:
    """Wrap sys.stdout/stderr with StreamMaskingWrapper if they are real
    OS-backed streams and not already wrapped. Idempotent."""
    if not isinstance(sys.stdout, StreamMaskingWrapper) and _is_real_stream(sys.stdout):
        sys.stdout = StreamMaskingWrapper(sys.stdout, masking_filter)
        logger.debug("Wrapped sys.stdout with StreamMaskingWrapper")
    if not isinstance(sys.stderr, StreamMaskingWrapper) and _is_real_stream(sys.stderr):
        sys.stderr = StreamMaskingWrapper(sys.stderr, masking_filter)
        logger.debug("Wrapped sys.stderr with StreamMaskingWrapper")


def install_masking_filter(
    secret_registry: Optional[SecretRegistry] = None,
    max_message_size: int = 5000,
    install_stdout_wrapper: bool = True,
) -> SecretMaskingFilter:
    """Install the shared masking filter on root and named-logger handlers,
    install the Logger.addHandler wrap so handlers created later are covered,
    and optionally wrap sys.stdout/stderr for raw writes.

    Re-invocation re-scans handlers (load-bearing for the executor
    re-initializing per execution and for re-install after a test-only
    uninstall — handlers added while the wrap was inert carry no filter, and
    re-arming the wrap only covers future addHandler calls; the scan closes
    the interval). On re-invocation ``max_message_size`` is ignored (first
    install wins); ``install_stdout_wrapper=True`` after an earlier ``False``
    call does wrap the streams.
    """
    global _installed_filter
    if _installed_filter is not None:
        # Already installed: re-scan handlers, re-add root filter if removed,
        # rebind registry if a different one was passed, honour
        # install_stdout_wrapper on refresh.
        _attach_filter_to_handlers(_installed_filter)
        root_logger = logging.getLogger()
        if _installed_filter not in root_logger.filters:
            root_logger.addFilter(_installed_filter)
        if (
            secret_registry is not None
            and secret_registry is not _installed_filter._registry
        ):
            logger.warning(
                "Rebinding SecretMaskingFilter registry on repeat install; "
                "the previous registry is no longer active. Use "
                "SecretRegistry.reset_instance() between installs to fully "
                "tear down first."
            )
            _installed_filter._registry = secret_registry  # type: ignore[attr-defined]
            with _installed_filter._pattern_lock:  # type: ignore[attr-defined]
                _installed_filter._last_version = -1  # type: ignore[attr-defined]
                _installed_filter._pattern = None  # type: ignore[attr-defined]
                _installed_filter._replacements = {}  # type: ignore[attr-defined]
        if install_stdout_wrapper:
            _wrap_std_streams(_installed_filter)
        return _installed_filter

    masking_filter = SecretMaskingFilter(
        secret_registry=secret_registry, max_message_size=max_message_size
    )
    root_logger = logging.getLogger()
    root_logger.addFilter(masking_filter)
    _installed_filter = masking_filter
    _install_addhandler_wrap()
    _attach_filter_to_handlers(masking_filter)
    logger.info("Installed SecretMaskingFilter on root logger and handlers")
    if install_stdout_wrapper:
        _wrap_std_streams(masking_filter)
    return masking_filter


def uninstall_masking_filter() -> None:
    """Test-only teardown of the shared masking filter.

    Precondition (enforced, not a defense): the caller guarantees no
    concurrent install or logging while this runs. Production code never
    calls this — the filter installs once per process and is never
    uninstalled; ``shutdown_secret_masking`` only drops the execution's
    secrets. Raises ``RuntimeError`` if not on the main thread or if the
    registry has live execution scopes, since tearing down under a live
    writer would unmask concurrent logs.
    """
    global _installed_filter
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(
            "uninstall_masking_filter() must be called on the main thread"
        )
    registry = SecretRegistry.get_instance()
    if registry.has_active_executions():
        raise RuntimeError(
            "uninstall_masking_filter() called while execution scopes are "
            "still active; ending one execution can never unmask another"
        )
    if _installed_filter is None:
        return
    f = _installed_filter
    _installed_filter = None
    root_logger = logging.getLogger()
    while f in root_logger.filters:
        root_logger.removeFilter(f)
    for _log, handler in _all_logger_handler_pairs():
        while f in handler.filters:
            handler.removeFilter(f)
    if isinstance(sys.stdout, StreamMaskingWrapper):
        sys.stdout = sys.stdout._original
    if isinstance(sys.stderr, StreamMaskingWrapper):
        sys.stderr = sys.stderr._original
    logger.info("Uninstalled SecretMaskingFilter")
