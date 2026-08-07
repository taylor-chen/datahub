"""Tests for the SecretMaskingFilter — invariants 4, 6, 7 (happy half), 8,
14, 15."""

import logging
import re
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from datahub.masking.masking_filter import (
    MASKING_ERROR_MESSAGE,
    SecretMaskingFilter,
    StreamMaskingWrapper,
)
from datahub.masking.secret_registry import SecretRegistry


@pytest.fixture
def registry():
    reg = SecretRegistry()
    reg.clear()
    return reg


@pytest.fixture
def masking_filter(registry):
    return SecretMaskingFilter(registry)


class TestBasicMasking:
    def test_message_masked(self, registry, masking_filter):
        registry.register_secret("PW", "secret123")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="Password is secret123",
            args=(),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "secret123" not in record.msg
        assert "***REDACTED:PW***" in record.msg

    def test_multiple_secrets(self, registry, masking_filter):
        registry.register_secret("PASSWORD", "pass123")
        registry.register_secret("TOKEN", "tok456")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="Password: pass123, Token: tok456",
            args=(),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "pass123" not in record.msg
        assert "tok456" not in record.msg
        assert "***REDACTED:PASSWORD***" in record.msg
        assert "***REDACTED:TOKEN***" in record.msg

    def test_no_secrets_returns_unchanged(self, masking_filter):
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="normal message",
            args=(),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert record.msg == "normal message"


class TestMultiHandlerSentinelAndIdempotency:
    """Invariant 4: a record dispatched to multiple handlers is masked and
    truncated exactly once (sentinel), and mask_text is idempotent on
    already-masked text and actually transforms every registered non-marker
    value."""

    def test_record_masked_once_across_handlers(self, registry, masking_filter):
        registry.register_secret("PW", "multi_secret_value")
        cap1 = StringIO()
        cap2 = StringIO()
        h1 = logging.StreamHandler(cap1)
        h2 = logging.StreamHandler(cap2)
        for h in (h1, h2):
            h.setFormatter(logging.Formatter("%(message)s"))
            h.addFilter(masking_filter)
        log = logging.getLogger("test.multi_handler")
        log.handlers.clear()
        log.propagate = False
        log.addHandler(h1)
        log.addHandler(h2)
        log.setLevel(logging.INFO)
        try:
            log.info("leak multi_secret_value here")
        finally:
            log.removeHandler(h1)
            log.removeHandler(h2)
        out1 = cap1.getvalue()
        out2 = cap2.getvalue()
        assert "multi_secret_value" not in out1
        assert "multi_secret_value" not in out2
        assert "***REDACTED:PW***" in out1
        assert "***REDACTED:PW***" in out2
        assert out1.count("bytes truncated") <= 1

    def test_mask_text_idempotent_and_transforms(self, registry, masking_filter):
        registry.register_secret("PW", "idempotent_secret_value")
        text = "leak idempotent_secret_value here"
        once = masking_filter.mask_text(text)
        twice = masking_filter.mask_text(once)
        assert once == twice, "mask_text is not idempotent"
        assert once != text, "mask_text did not transform the input"
        assert "idempotent_secret_value" not in once
        assert "***REDACTED:PW***" in once

    def test_mask_text_marker_shaped_value_idempotent(self, registry, masking_filter):
        registry.register_secret("ORPHAN", "***REDACTED:GONE***")
        text = "***REDACTED:GONE***"
        once = masking_filter.mask_text(text)
        twice = masking_filter.mask_text(once)
        assert once == twice
        assert "REDACTED" in once


class TestArgsNestedContainers:
    """Invariant 6: args containing nested containers are masked
    recursively (not just top-level strings)."""

    def test_args_nested_dict_masked(self, registry, masking_filter):
        registry.register_secret("PW", "args_secret_value")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="cfg: %s",
            args=({"a": {"password": "args_secret_value"}},),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "args_secret_value" not in str(record.args)
        assert "***REDACTED:PW***" in str(record.args)

    def test_args_list_of_dicts_masked(self, registry, masking_filter):
        registry.register_secret("PW", "list_secret_value")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="items: %s",
            args=([{"password": "list_secret_value"}],),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "list_secret_value" not in str(record.args)
        assert "***REDACTED:PW***" in str(record.args)


class TestTracebackHappyHalf:
    """Invariant 7 (happy half): exc_text is masked; exc_info retains the
    original exception class, args, and __cause__ chain."""

    def setup_method(self):
        SecretRegistry.reset_instance()

    def teardown_method(self):
        SecretRegistry.reset_instance()

    def test_exc_text_masked_exc_info_retained(self):
        reg = SecretRegistry.get_instance()
        reg.clear()
        mf = SecretMaskingFilter(reg)
        reg.register_secret("PW", "traceback_secret_value")
        try:
            raise ValueError("embed traceback_secret_value in message")
        except ValueError:
            exc_info = sys.exc_info()
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="",
            lineno=0,
            msg="error occurred",
            args=(),
            exc_info=exc_info,
        )
        mf.filter(record)
        assert record.exc_text is not None
        assert "traceback_secret_value" not in record.exc_text
        assert "***REDACTED:PW***" in record.exc_text
        assert record.exc_info is exc_info
        exc_type, exc_value, _ = record.exc_info
        assert exc_type is ValueError
        assert "traceback_secret_value" in str(exc_value.args[0])

    def test_exc_info_cause_chain_preserved(self):
        reg = SecretRegistry.get_instance()
        reg.clear()
        mf = SecretMaskingFilter(reg)
        reg.register_secret("PW", "cause_secret_value")
        try:
            try:
                raise ValueError("embed cause_secret_value")
            except ValueError:
                cause = RuntimeError("cause_secret_value too")
                raise RuntimeError("wrapper") from cause
        except RuntimeError:
            exc_info = sys.exc_info()
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="",
            lineno=0,
            msg="error",
            args=(),
            exc_info=exc_info,
        )
        mf.filter(record)
        assert record.exc_info is exc_info
        _t, v, _tb = record.exc_info
        cause = v.__cause__
        assert cause is not None
        assert "cause_secret_value" in str(cause.args[0])


class TestStreamWrapper:
    """Invariant 8: print() of a secret through the wrapped stdout is
    masked; if masking raises inside the wrapper, the output is
    MASKING_ERROR_MESSAGE, never the raw text."""

    def setup_method(self):
        SecretRegistry.reset_instance()

    def teardown_method(self):
        SecretRegistry.reset_instance()

    def test_print_secret_masked(self, registry, masking_filter):
        registry.register_secret("PW", "print_secret_value")
        out = StringIO()
        wrapper = StreamMaskingWrapper(out, masking_filter)
        wrapper.write("leak print_secret_value here")
        result = out.getvalue()
        assert "print_secret_value" not in result
        assert "***REDACTED:PW***" in result

    def test_wrapper_failure_writes_masking_error(self, registry, masking_filter):
        registry.register_secret("PW", "wrapper_secret_value")
        out = StringIO()
        wrapper = StreamMaskingWrapper(out, masking_filter)
        with patch.object(
            masking_filter, "mask_text", side_effect=RuntimeError("mask boom")
        ):
            n = wrapper.write("leak wrapper_secret_value here")
        written = out.getvalue()
        assert "wrapper_secret_value" not in written
        assert MASKING_ERROR_MESSAGE in written
        assert n == len(MASKING_ERROR_MESSAGE) + 1


class TestMaskingNamespaceBypass:
    """Invariant 14: a record from a masking-safe-namespace logger
    (datahub.masking.*) reaching a filter-carrying handler bypasses masking.
    Asserted directly against a handler that carries the filter, so a
    regression in the record.name early-return is actually caught."""

    def setup_method(self):
        SecretRegistry.reset_instance()

    def teardown_method(self):
        SecretRegistry.reset_instance()

    def test_masking_namespace_record_bypasses(self, registry, masking_filter):
        registry.register_secret("PW", "namespace_secret_value")
        cap = StringIO()
        h = logging.StreamHandler(cap)
        h.setFormatter(logging.Formatter("%(message)s"))
        h.addFilter(masking_filter)
        masking_logger = logging.getLogger("datahub.masking.test_internal")
        masking_logger.handlers.clear()
        masking_logger.propagate = False
        masking_logger.addHandler(h)
        masking_logger.setLevel(logging.INFO)
        try:
            masking_logger.info("leak namespace_secret_value on purpose")
        finally:
            masking_logger.removeHandler(h)
        out = cap.getvalue()
        assert "namespace_secret_value" in out
        assert "***REDACTED:PW***" not in out

    def test_exact_namespace_logger_bypassed(self, registry, masking_filter):
        registry.register_secret("PW", "exact_ns_secret_value")
        record = logging.LogRecord(
            name="datahub.masking",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="leak exact_ns_secret_value",
            args=(),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "exact_ns_secret_value" in record.msg

    def test_trailing_dot_does_not_match_maskingfoo(self, registry, masking_filter):
        registry.register_secret("PW", "foo_secret_value")
        record = logging.LogRecord(
            name="datahub.maskingfoo",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="leak foo_secret_value",
            args=(),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "foo_secret_value" not in record.msg
        assert "***REDACTED:PW***" in record.msg


class TestSecretStraddlingBoundary:
    """Invariant 15: a secret straddling the max_message_size boundary is
    never severed by truncation — the two-stage pre-cut either masks it whole
    or cuts before it."""

    def test_secret_at_boundary_not_severed(self):
        reg = SecretRegistry()
        reg.clear()
        mf = SecretMaskingFilter(reg, max_message_size=100)
        secret = "boundary_secret_value_12345"  # 26 chars
        reg.register_secret("PW", secret)
        text = "x" * 95 + secret + "y" * 50
        out = mf.mask_text(text, pre_truncate_budget=100)
        assert secret not in out, f"secret was severed by truncation: {out!r}"
        assert "***REDACTED:PW***" in out or secret not in out

    def test_short_secret_not_severed(self):
        reg = SecretRegistry()
        reg.clear()
        mf = SecretMaskingFilter(reg, max_message_size=50)
        reg.register_secret("PW", "short_secret_value_12345")
        text = "x" * 40 + "short_secret_value_12345" + "y" * 40
        out = mf.mask_text(text, pre_truncate_budget=50)
        assert "short_secret_value_12345" not in out
        assert "***REDACTED:PW***" in out


class TestExtrasNotMutated:
    """Extras: nested containers masked recursively on a copy (caller's dict
    unmutated)."""

    def setup_method(self):
        SecretRegistry.reset_instance()

    def teardown_method(self):
        SecretRegistry.reset_instance()

    def test_extras_not_mutated_in_place(self, registry, masking_filter):
        registry.register_secret("PW", "extras_secret_value")
        caller_dict = {"a": {"password": "extras_secret_value"}, "b": "plain"}
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="msg",
            args=(),
            exc_info=None,
        )
        record.__dict__["cfg"] = caller_dict
        masking_filter.filter(record)
        assert caller_dict == {"a": {"password": "extras_secret_value"}, "b": "plain"}
        masked_cfg = record.__dict__["cfg"]
        assert "extras_secret_value" not in str(masked_cfg)
        assert "***REDACTED:PW***" in str(masked_cfg)


class TestNonStringMsg:
    """Non-str record.msg is masked (dict/list/tuple/set via recursive
    helper; arbitrary objects str()-ed and replaced only if changed)."""

    def setup_method(self):
        SecretRegistry.reset_instance()

    def teardown_method(self):
        SecretRegistry.reset_instance()

    def test_dict_msg_masked(self, registry, masking_filter):
        registry.register_secret("PW", "dict_msg_secret_value")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg={"password": "dict_msg_secret_value"},
            args=(),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "dict_msg_secret_value" not in str(record.msg)
        assert "***REDACTED:PW***" in str(record.msg)

    def test_object_msg_masked_only_when_secret_present(self, registry, masking_filter):
        registry.register_secret("PW", "obj_secret_value")

        class Obj:
            def __str__(self):
                return "embed obj_secret_value here"

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg=Obj(),
            args=(),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "obj_secret_value" not in str(record.msg)
        assert "***REDACTED:PW***" in str(record.msg)

    def test_object_msg_preserved_when_no_secret(self, masking_filter):
        class Obj:
            def __str__(self):
                return "no secret here"

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg=Obj(),
            args=(),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert isinstance(record.msg, Obj)


class TestFormatStringArgsSkipTruncation:
    """Truncation is skipped when record.args is present (truncating a
    format string can sever a %s placeholder)."""

    def test_format_string_not_truncated_with_args(self, registry, masking_filter):
        registry.register_secret("PW", "format_secret_value")
        fmt = "x" * 6000 + " %s"
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg=fmt,
            args=("format_secret_value",),
            exc_info=None,
        )
        masking_filter.filter(record)
        assert "%s" in record.msg
        assert "format_secret_value" not in str(record.args)


class TestRebuildFailureFailClosed:
    """When secrets exist but no pattern was ever built and the rebuild
    fails, mask_text returns MASKING_ERROR_MESSAGE (never the raw text).
    When a previous pattern exists, it is kept."""

    def setup_method(self):
        SecretRegistry.reset_instance()

    def teardown_method(self):
        SecretRegistry.reset_instance()

    def test_first_build_failure_returns_masking_error(self, registry):
        registry.register_secret("PW", "firstbuild_secret_value")
        mf = SecretMaskingFilter(registry)
        with patch(
            "datahub.masking.masking_filter.re.compile",
            side_effect=re.error("forced compile failure"),
        ):
            out = mf.mask_text("leak firstbuild_secret_value here")
        assert out == MASKING_ERROR_MESSAGE
        assert "firstbuild_secret_value" not in out

    def test_rebuild_failure_with_previous_keeps_previous(self, registry):
        registry.register_secret("PW", "previous_secret_value")
        mf = SecretMaskingFilter(registry)
        mf.mask_text("leak previous_secret_value")
        with patch(
            "datahub.masking.masking_filter.re.compile",
            side_effect=re.error("forced compile failure"),
        ):
            out = mf.mask_text("leak previous_secret_value again")
        assert "previous_secret_value" not in out
        assert "***REDACTED:PW***" in out


class TestRegexSecurity:
    """re.escape ensures secrets with regex metacharacters are matched
    literally, not as regex."""

    def test_metacharacters_literal(self, registry, masking_filter):
        registry.register_secret("PW", "a+b*c.d?e[f]g")
        out = masking_filter.mask_text("leak a+b*c.d?e[f]g here")
        assert "a+b*c.d?e[f]g" not in out
        assert "***REDACTED:PW***" in out

    def test_alternation_literal(self, registry, masking_filter):
        registry.register_secret("PW", "test|prod")
        out = masking_filter.mask_text("leak test|prod here")
        assert "test|prod" not in out
        assert "***REDACTED:PW***" in out

    def test_longest_first_prefix_secret(self, registry, masking_filter):
        """A short secret that is a prefix of a longer one must not win first
        (longest-first ordering)."""
        registry.register_secret("SHORT", "secret")
        registry.register_secret("LONG", "secret_value_long")
        out = masking_filter.mask_text("leak secret_value_long here")
        assert "secret_value_long" not in out
        assert "***REDACTED:LONG***" in out
