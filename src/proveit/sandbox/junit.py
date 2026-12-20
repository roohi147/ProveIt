"""Safe JUnit XML parser for deterministic pytest test classification."""

from __future__ import annotations

import contextlib
import re
import xml.etree.ElementTree as ET

from proveit.sandbox.models import JUnitCaseStatus, JUnitReport, JUnitTestCase

_UNSAFE_XML_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when JUnit XML is malformed or contains unsafe XML directives."""


def parse_junit_xml(xml_text: str) -> JUnitReport:
    """Parse pytest JUnit XML safely (rejecting DTD/XXE) into `JUnitReport`."""
    if not xml_text.strip():
        raise JUnitParseError("Empty JUnit XML content.")
    if _UNSAFE_XML_RE.search(xml_text):
        raise JUnitParseError("Unsafe XML directive (DOCTYPE/ENTITY) rejected.")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"Malformed JUnit XML: {exc}") from exc

    if root.tag == "testsuite":
        suites = [root]
    elif root.tag == "testsuites":
        suites = list(root.findall("testsuite"))
    else:
        raise JUnitParseError(f"Unexpected JUnit root tag: {root.tag!r}")

    cases: list[JUnitTestCase] = []
    passed = 0
    failed = 0
    errors = 0
    skipped = 0
    total_time = 0.0

    for suite in suites:
        suite_time_raw = suite.attrib.get("time", "0")
        with contextlib.suppress(ValueError):
            total_time += float(suite_time_raw)

        for tc in suite.findall("testcase"):
            classname = tc.attrib.get("classname", "")
            name = tc.attrib.get("name", "")
            try:
                tc_time = float(tc.attrib.get("time", "0"))
            except ValueError:
                tc_time = 0.0

            failure_el = tc.find("failure")
            error_el = tc.find("error")
            skipped_el = tc.find("skipped")

            if failure_el is not None:
                failed += 1
                cases.append(
                    JUnitTestCase(
                        classname=classname,
                        name=name,
                        status=JUnitCaseStatus.FAILED,
                        time_seconds=tc_time,
                        failure_type=failure_el.attrib.get("type")
                        or _infer_exc_type(failure_el.text or ""),
                        message=failure_el.attrib.get("message", ""),
                        details=(failure_el.text or "").strip(),
                    )
                )
            elif error_el is not None:
                errors += 1
                cases.append(
                    JUnitTestCase(
                        classname=classname,
                        name=name,
                        status=JUnitCaseStatus.ERROR,
                        time_seconds=tc_time,
                        failure_type=error_el.attrib.get("type")
                        or _infer_exc_type(error_el.text or ""),
                        message=error_el.attrib.get("message", ""),
                        details=(error_el.text or "").strip(),
                    )
                )
            elif skipped_el is not None:
                skipped += 1
                cases.append(
                    JUnitTestCase(
                        classname=classname,
                        name=name,
                        status=JUnitCaseStatus.SKIPPED,
                        time_seconds=tc_time,
                        message=skipped_el.attrib.get("message", ""),
                        details=(skipped_el.text or "").strip(),
                    )
                )
            else:
                passed += 1
                cases.append(
                    JUnitTestCase(
                        classname=classname,
                        name=name,
                        status=JUnitCaseStatus.PASSED,
                        time_seconds=tc_time,
                    )
                )

    return JUnitReport(
        total=len(cases),
        passed=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        duration_seconds=round(total_time, 6),
        cases=tuple(cases),
    )


_EXC_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b")


def _infer_exc_type(trace_text: str) -> str | None:
    matches = _EXC_RE.findall(trace_text)
    return matches[-1] if matches else None
