"""Foundational domain models shared across Ask and Review."""

from __future__ import annotations

from enum import StrEnum


class EvidenceLevel(StrEnum):
    """Evidence strength assigned to every Ask claim and Review finding."""

    PROVEN = "PROVEN"
    CONFIRMED = "CONFIRMED"
    UNVERIFIED = "UNVERIFIED"
