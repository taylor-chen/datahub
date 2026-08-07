"""Bootstrap for the secret-masking infrastructure.

The filter + excepthook + stream wrappers install once per process and are
never uninstalled in production. ``shutdown_secret_masking`` only drops the
execution's secrets from the registry; ending one execution can never unmask
another because nothing touches logging state after install. Per-execution
scoping is what keeps the regex bounded to the concurrent working set in a
long-lived worker.
"""

import logging
import sys
import threading
import traceback
from typing import Optional

from datahub.masking.logging_utils import get_masking_safe_logger
from datahub.masking.masking_filter import install_masking_filter
from datahub.masking.secret_registry import SecretRegistry, is_masking_enabled

logger = get_masking_safe_logger(__name__)

_bootstrap_completed = False
_bootstrap_error: Optional[Exception] = None
_original_excepthook = None
_disabled_warned = False
_bootstrap_lock = threading.Lock()

MASKING_ERROR_NOTE = "[masking failed; traceback suppressed for security]"


def is_bootstrapped() -> bool:
    """True once the filter + excepthook + stream wrappers are installed."""
    return _bootstrap_completed


def get_bootstrap_error() -> Optional[Exception]:
    """Return the last install error, or None if install succeeded."""
    return _bootstrap_error


def reset_bootstrap_state() -> None:
    """Test-only: clear the bootstrap latch and warn-once flags.

    Called by ``SecretRegistry.reset_instance`` so the next
    ``initialize_secret_masking`` re-installs rather than short-circuiting on
    a stranded latch, and so warn-once flags reset across tests in the same
    session.
    """
    global _bootstrap_completed, _bootstrap_error, _disabled_warned
    with _bootstrap_lock:
        _bootstrap_completed = False
        _bootstrap_error = None
        _disabled_warned = False


def _install_exception_hook(registry: SecretRegistry) -> None:
    """Install a process-lifetime excepthook that masks the traceback.

    If masking itself fails, print only the exception class name plus a
    masking-error note — never the full unmasked traceback (the prior
    fallback called the original hook with the unmasked traceback, fail-open).
    """
    global _original_excepthook
    if _original_excepthook is None:
        _original_excepthook = sys.excepthook

    from datahub.masking.masking_filter import SecretMaskingFilter

    masking_filter = SecretMaskingFilter(registry)

    def masking_excepthook(exc_type, exc_value, exc_traceback) -> None:
        try:
            tb_text = "".join(
                traceback.format_exception(exc_type, exc_value, exc_traceback)
            )
            masked = masking_filter.mask_text(tb_text)
            sys.stderr.write(masked)
        except Exception:
            sys.stderr.write(f"{exc_type.__name__}: {MASKING_ERROR_NOTE}\n")

    sys.excepthook = masking_excepthook
    logger.debug("Installed masking exception hook")


def initialize_secret_masking(
    max_message_size: int = 5000,
    force: bool = False,
) -> Optional[str]:
    """Install masking infrastructure and open a per-execution secret scope.

    Returns the execution token (opaque string) for this scope, or ``None``
    if masking is disabled by configuration. Raises ``RuntimeError`` if
    masking is enabled but installation failed (fail-loud for a security
    control: a silent None on failure left no signal).

    ``force`` is accepted and ignored — the filter installs once for the
    process lifetime and every call opens a per-execution scope, so there is
    nothing to force. Kept only for backward compatibility.
    """
    global _bootstrap_completed, _bootstrap_error, _disabled_warned

    if not is_masking_enabled():
        if not _disabled_warned:
            logger.warning(
                "Secret masking is DISABLED via "
                "DATAHUB_DISABLE_SECRET_MASKING. Sensitive information will "
                "be exposed in logs. Only use this for debugging."
            )
            _disabled_warned = True
        return None

    registry = SecretRegistry.get_instance()
    with _bootstrap_lock:
        if not _bootstrap_completed:
            try:
                logger.info("Initializing secret masking infrastructure")
                install_masking_filter(
                    secret_registry=registry,
                    max_message_size=max_message_size,
                    install_stdout_wrapper=True,
                )
                _install_exception_hook(registry)
                logging.captureWarnings(True)
                try:
                    import http.client

                    http.client.HTTPConnection.debuglevel = 0
                except Exception:
                    pass
                for logger_name in [
                    "urllib3",
                    "urllib3.connectionpool",
                    "urllib3.util.retry",
                    "requests",
                ]:
                    try:
                        logging.getLogger(logger_name).setLevel(logging.INFO)
                    except Exception:
                        pass
                _bootstrap_completed = True
                _bootstrap_error = None
                logger.info(
                    "Secret masking infrastructure initialized; secrets "
                    "will be registered automatically as they are loaded."
                )
            except Exception as e:
                _bootstrap_error = e
                logger.critical(
                    "Failed to initialize secret masking: %s. Secrets may "
                    "reach logs unmasked.",
                    e,
                    exc_info=True,
                )
                raise RuntimeError(f"Secret masking installation failed: {e}") from e
        return registry.begin_execution()


def shutdown_secret_masking(execution_id: Optional[str] = None) -> None:
    """End the current execution's masking scope.

    Only drops this execution's secrets from the registry. No logging
    teardown, no excepthook restore, no latch clearing — the filter installs
    once and is never uninstalled in production.
    """
    SecretRegistry.get_instance().end_execution(execution_id)
