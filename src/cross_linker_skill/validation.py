"""Input validation for MCP tool parameters."""

import re
from typing import Optional

from .utils.normalize import normalize_linkedin_url


_GITHUB_USERNAME_RE = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9\-]{0,37}[a-zA-Z0-9])?$")
_X_USERNAME_RE = re.compile(r"^@?[a-zA-Z0-9_]{1,15}$")
_LINKEDIN_URL_RE = re.compile(
    r"^https://www\.linkedin\.com/(in|company)/[^/?#]+$",
    re.IGNORECASE,
)


class ValidationError(Exception):
    """Raised when input validation fails."""

    def __init__(self, field: str, message: str):
        self.field = field
        self.message = message
        super().__init__(f"{field}: {message}")


def validate_github_username(username: str) -> str:
    """Validate and return cleaned GitHub username."""
    username = username.strip().lstrip("@")
    if not username:
        raise ValidationError("username", "GitHub username cannot be empty")
    if not _GITHUB_USERNAME_RE.match(username):
        raise ValidationError(
            "username",
            f"Invalid GitHub username '{username}'. Must be 1-39 alphanumeric characters or hyphens, "
            "cannot start/end with hyphen.",
        )
    return username


def validate_x_username(username: str) -> str:
    """Validate and return cleaned X/Twitter username (without @)."""
    username = username.strip()
    if not username:
        raise ValidationError("username", "X username cannot be empty")
    if not _X_USERNAME_RE.match(username):
        raise ValidationError(
            "username",
            f"Invalid X username '{username}'. Must be 1-15 alphanumeric characters or underscores.",
        )
    return username.lstrip("@")


def validate_linkedin_url(url: str) -> str:
    """Validate and return cleaned LinkedIn URL."""
    raw_url = url.strip()
    if not raw_url:
        raise ValidationError("username", "LinkedIn URL cannot be empty")
    normalized_url = normalize_linkedin_url(raw_url)
    if not _LINKEDIN_URL_RE.match(normalized_url):
        raise ValidationError(
            "username",
            f"Invalid LinkedIn URL '{url}'. Must be a full URL like "
            "'https://www.linkedin.com/in/john-doe'.",
        )
    return normalized_url


def validate_platform_input(username: str, platform: str) -> str:
    """Validate username/URL based on the source platform. Returns cleaned value."""
    if platform == "github":
        return validate_github_username(username)
    elif platform == "x":
        return validate_x_username(username)
    elif platform == "linkedin":
        return validate_linkedin_url(username)
    else:
        raise ValidationError("source", f"Unknown platform '{platform}'")
