"""Tests for normalize utilities."""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cross_linker_skill.utils.normalize import (
    normalize_linkedin_url,
    normalize_twitter_url,
    normalize_url,
)


class TestNormalizeLinkedInUrl:
    def test_basic_profile(self):
        assert normalize_linkedin_url("https://www.linkedin.com/in/john-doe") == "https://www.linkedin.com/in/john-doe"

    def test_no_scheme(self):
        assert normalize_linkedin_url("linkedin.com/in/john-doe") == "https://www.linkedin.com/in/john-doe"

    def test_trailing_slash(self):
        assert normalize_linkedin_url("https://www.linkedin.com/in/john-doe/") == "https://www.linkedin.com/in/john-doe"

    def test_locale_suffix(self):
        assert normalize_linkedin_url("https://www.linkedin.com/in/john-doe/en") == "https://www.linkedin.com/in/john-doe"

    def test_company_page(self):
        assert normalize_linkedin_url("https://linkedin.com/company/acme") == "https://www.linkedin.com/company/acme"

    def test_non_linkedin(self):
        assert normalize_linkedin_url("https://github.com/torvalds") == "https://github.com/torvalds"

    def test_empty(self):
        assert normalize_linkedin_url("") == ""

    def test_none(self):
        assert normalize_linkedin_url(None) is None


class TestNormalizeTwitterUrl:
    def test_https_twitter(self):
        assert normalize_twitter_url("https://twitter.com/elonmusk") == "https://x.com/elonmusk"

    def test_http_twitter(self):
        assert normalize_twitter_url("http://twitter.com/elonmusk") == "https://x.com/elonmusk"

    def test_www_twitter(self):
        assert normalize_twitter_url("https://www.twitter.com/elonmusk") == "https://x.com/elonmusk"

    def test_mobile_twitter(self):
        assert normalize_twitter_url("https://mobile.twitter.com/elonmusk") == "https://x.com/elonmusk"

    def test_already_x(self):
        assert normalize_twitter_url("https://x.com/elonmusk") == "https://x.com/elonmusk"

    def test_non_twitter(self):
        assert normalize_twitter_url("https://github.com/torvalds") == "https://github.com/torvalds"

    def test_none(self):
        assert normalize_twitter_url(None) is None


class TestNormalizeUrl:
    def test_strips_trailing_slash(self):
        assert normalize_url("https://x.com/elonmusk/") == "https://x.com/elonmusk"

    def test_normalizes_twitter(self):
        assert normalize_url("https://twitter.com/elonmusk") == "https://x.com/elonmusk"
