#!/usr/bin/env python3
"""Unit tests for the exclusion watchlist policy (exclusion.py).

Run:  pytest test_exclusion.py -v
"""

import pytest

from exclusion import ExclusionPolicy, load_exclusion_policy, parse_exclusion_symbols


class TestParseExclusionSymbols:
    def test_typical_response(self):
        watchlist = {
            "results": [
                {"symbol": "ANT", "object_type": "instrument"},
                {"symbol": "AAPL", "object_type": "instrument"},
            ]
        }
        assert parse_exclusion_symbols(watchlist) == {"ANT", "AAPL"}

    def test_empty_results(self):
        assert parse_exclusion_symbols({"results": []}) == set()

    def test_missing_results_key(self):
        assert parse_exclusion_symbols({}) == set()

    def test_none_results(self):
        assert parse_exclusion_symbols({"results": None}) == set()

    def test_skips_entries_without_symbol(self):
        watchlist = {
            "results": [
                {"symbol": "ANT"},
                {"symbol": None},
                {"symbol": ""},
                {"object_type": "instrument"},
                "not-a-dict",
            ]
        }
        assert parse_exclusion_symbols(watchlist) == {"ANT"}

    def test_none_response_raises(self):
        # robin_stocks returns None on HTTP errors; must not look like "nothing
        # excluded", otherwise exclusion silently stops working.
        with pytest.raises(ValueError):
            parse_exclusion_symbols(None)


class TestExclusionPolicy:
    def test_excluded_symbol_is_blocked(self):
        policy = ExclusionPolicy({"ANT", "TLRY"})
        assert policy.blocks_sell("ANT") is True

    def test_non_excluded_symbol_is_allowed(self):
        policy = ExclusionPolicy({"ANT", "TLRY"})
        assert policy.blocks_sell("AAPL") is False

    def test_empty_policy_allows_everything(self):
        assert ExclusionPolicy().blocks_sell("ANT") is False

    def test_load_error_blocks_every_sell(self):
        # Fail closed: unknown exclusions must never be treated as "none".
        policy = ExclusionPolicy(error=RuntimeError("api down"))
        assert policy.all_sells_blocked is True
        assert policy.blocks_sell("ANT") is True
        assert policy.blocks_sell("AAPL") is True


class TestLoadExclusionPolicy:
    def test_enabled_loads_symbols(self):
        calls = []

        def fake_fetch(name):
            calls.append(name)
            return {"results": [{"symbol": "ANT"}, {"symbol": "DKNG"}]}

        policy = load_exclusion_policy(fake_fetch, "Exclusion", enabled=True)

        assert calls == ["Exclusion"]
        assert policy.all_sells_blocked is False
        assert policy.symbols == {"ANT", "DKNG"}
        assert policy.blocks_sell("ANT") is True

    def test_fetch_failure_is_error_not_empty(self):
        def failing_fetch(name):
            raise RuntimeError("404 Not found")

        policy = load_exclusion_policy(failing_fetch, "Exclusion", enabled=True)

        assert policy.all_sells_blocked is True
        assert isinstance(policy.error, RuntimeError)
        assert policy.blocks_sell("ANT") is True

    def test_none_response_is_error(self):
        policy = load_exclusion_policy(lambda name: None, "Exclusion", enabled=True)

        assert policy.all_sells_blocked is True
        assert policy.blocks_sell("ANT") is True

    def test_disabled_does_not_fetch(self):
        def exploding_fetch(name):
            raise AssertionError("fetch must not be called when disabled")

        policy = load_exclusion_policy(exploding_fetch, "Exclusion", enabled=False)

        assert policy.all_sells_blocked is False
        assert policy.blocks_sell("ANT") is False

    def test_live_ant_regression(self):
        # Shape taken from the production account: ANT sits in Exclusion.
        watchlist = {
            "results": [
                {"symbol": "ANT"},
                {"symbol": "AGM.A"},
                {"symbol": "RLX"},
                {"symbol": "KTOS"},
            ]
        }
        policy = load_exclusion_policy(lambda name: watchlist, "Exclusion")
        assert policy.blocks_sell("ANT") is True
