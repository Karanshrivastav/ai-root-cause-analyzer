"""
tests/test_pii_masker.py
-------------------------
Unit tests for the PII masking utility.
"""

from __future__ import annotations

import pytest

from app.utils.pii_masker import contains_pii, mask_pii, mask_pii_lines


class TestMaskPii:

    def test_masks_ipv4(self):
        text = "Connection from 192.168.1.100 timed out"
        result = mask_pii(text)
        assert "192.168.1.100" not in result
        assert "[MASKED_IP]" in result

    def test_masks_email(self):
        text = "User john.doe@example.com submitted a request"
        result = mask_pii(text)
        assert "john.doe@example.com" not in result
        assert "[MASKED_EMAIL]" in result

    def test_masks_bearer_token(self):
        text = "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def"
        result = mask_pii(text)
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in result

    def test_masks_aws_access_key(self):
        text = "Using AWS key AKIAIOSFODNN7EXAMPLE for S3 access"
        result = mask_pii(text)
        assert "AKIAIOSFODNN7EXAMPLE" not in result
        assert "[MASKED_AWS_KEY]" in result

    def test_masks_jwt(self):
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMTIzIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        text = f"Token: {jwt}"
        result = mask_pii(text)
        assert jwt not in result
        assert "[MASKED_JWT]" in result

    def test_masks_password_field(self):
        text = "Connecting with password=superSecretPassword123"
        result = mask_pii(text)
        assert "superSecretPassword123" not in result
        assert "[MASKED_CREDENTIAL]" in result

    def test_masks_us_ssn(self):
        text = "SSN found: 123-45-6789 in request"
        result = mask_pii(text)
        assert "123-45-6789" not in result
        assert "[MASKED_SSN]" in result

    def test_masks_api_key(self):
        text = "STRIPE_API_KEY_PLACEHOLDER"
        result = mask_pii(text)
        assert "STRIPE_API_KEY_PLACEHOLDER" not in result

    def test_no_pii_unchanged(self):
        text = "Application started on port 8080 with 4 worker threads"
        result = mask_pii(text)
        # Port number should NOT be masked (it's too short for IP)
        assert "8080" in result

    def test_multiple_pii_types_in_one_line(self):
        text = (
            "ERROR [app] User admin@corp.com from 10.0.0.1 "
            "with password=topsecret failed login"
        )
        result = mask_pii(text)
        assert "admin@corp.com" not in result
        assert "10.0.0.1" not in result
        assert "topsecret" not in result

    def test_empty_string(self):
        assert mask_pii("") == ""

    def test_uuid_masking_optional(self):
        uuid_text = "Request id=550e8400-e29b-41d4-a716-446655440000 failed"
        # Default: UUIDs NOT masked
        result_default = mask_pii(uuid_text)
        assert "550e8400-e29b-41d4-a716-446655440000" in result_default

        # With mask_uuids=True
        result_masked = mask_pii(uuid_text, mask_uuids=True)
        assert "550e8400-e29b-41d4-a716-446655440000" not in result_masked
        assert "[MASKED_UUID]" in result_masked


class TestMaskPiiLines:

    def test_applies_to_all_lines(self):
        lines = [
            "ERROR from 192.168.1.1",
            "User test@example.com logged out",
            "Normal log line",
        ]
        result = mask_pii_lines(lines)
        assert len(result) == 3
        assert "192.168.1.1" not in result[0]
        assert "test@example.com" not in result[1]
        assert result[2] == "Normal log line"

    def test_empty_list(self):
        assert mask_pii_lines([]) == []


class TestContainsPii:

    def test_detects_email(self):
        assert contains_pii("contact user@domain.com for info")

    def test_detects_ip(self):
        assert contains_pii("request from 10.0.0.5")

    def test_no_pii(self):
        assert not contains_pii("application started successfully on port 8080")

    def test_empty_string(self):
        assert not contains_pii("")