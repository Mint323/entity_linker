"""Tests for cross_linker_skill.validation module."""

import pytest
from cross_linker_skill.validation import (
    validate_github_username,
    validate_x_username,
    validate_linkedin_url,
    validate_platform_input,
    ValidationError,
)


class TestValidateGithubUsername:
    def test_valid_simple(self):
        assert validate_github_username("torvalds") == "torvalds"

    def test_valid_with_hyphens(self):
        assert validate_github_username("my-user-name") == "my-user-name"

    def test_strips_whitespace(self):
        assert validate_github_username("  torvalds  ") == "torvalds"

    def test_strips_at_prefix(self):
        assert validate_github_username("@torvalds") == "torvalds"

    def test_empty_raises(self):
        with pytest.raises(ValidationError, match="cannot be empty"):
            validate_github_username("")

    def test_too_long_raises(self):
        with pytest.raises(ValidationError, match="Invalid GitHub username"):
            validate_github_username("a" * 40)

    def test_starts_with_hyphen_raises(self):
        with pytest.raises(ValidationError, match="Invalid GitHub username"):
            validate_github_username("-invalid")

    def test_special_chars_raises(self):
        with pytest.raises(ValidationError, match="Invalid GitHub username"):
            validate_github_username("user/name")


class TestValidateXUsername:
    def test_valid_simple(self):
        assert validate_x_username("elonmusk") == "elonmusk"

    def test_strips_at(self):
        assert validate_x_username("@elonmusk") == "elonmusk"

    def test_empty_raises(self):
        with pytest.raises(ValidationError, match="cannot be empty"):
            validate_x_username("")

    def test_too_long_raises(self):
        with pytest.raises(ValidationError, match="Invalid X username"):
            validate_x_username("a" * 16)

    def test_special_chars_raises(self):
        with pytest.raises(ValidationError, match="Invalid X username"):
            validate_x_username("user-name")


class TestValidateLinkedinUrl:
    def test_valid_url(self):
        assert validate_linkedin_url("https://www.linkedin.com/in/john-doe") == "https://www.linkedin.com/in/john-doe"

    def test_valid_without_www(self):
        assert validate_linkedin_url("https://linkedin.com/in/john-doe") == "https://linkedin.com/in/john-doe"

    def test_empty_raises(self):
        with pytest.raises(ValidationError, match="cannot be empty"):
            validate_linkedin_url("")

    def test_invalid_domain_raises(self):
        with pytest.raises(ValidationError, match="Invalid LinkedIn URL"):
            validate_linkedin_url("https://example.com/in/john")

    def test_missing_path_raises(self):
        with pytest.raises(ValidationError, match="Invalid LinkedIn URL"):
            validate_linkedin_url("https://linkedin.com/john-doe")


class TestValidatePlatformInput:
    def test_github(self):
        assert validate_platform_input("torvalds", "github") == "torvalds"

    def test_x(self):
        assert validate_platform_input("@elonmusk", "x") == "elonmusk"

    def test_linkedin(self):
        url = "https://www.linkedin.com/in/john-doe"
        assert validate_platform_input(url, "linkedin") == url

    def test_unknown_platform_raises(self):
        with pytest.raises(ValidationError, match="Unknown platform"):
            validate_platform_input("user", "facebook")
