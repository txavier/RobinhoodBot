"""Exclusion-watchlist policy for RobinhoodBot.

The exclusion watchlist was originally consulted only when choosing buys
(auto_invest) and when pruning the trading watchlist. It now also gates
automatic sells, so a held position the user excluded is not liquidated by
take-profit, stop-loss, trailing-stop or death-cross.

This module is deliberately dependency-free: main.py imports robin_stocks,
pandas and ta, which makes it awkward to unit test. The policy lives here so it
can be exercised with plain pytest.
"""


class ExclusionPolicy:
    """Decides whether an automated sell is allowed for a symbol."""

    def __init__(self, symbols=(), error=None):
        self.symbols = frozenset(symbols)
        # Any exception raised while loading the watchlist. Non-None means we
        # could not determine what is excluded, so every sell is blocked
        # (fail closed) rather than risking an excluded position.
        self.error = error

    @property
    def all_sells_blocked(self):
        """True when the exclusion watchlist could not be loaded."""
        return self.error is not None

    def blocks_sell(self, symbol):
        """True if `symbol` must not be auto-sold this scan."""
        if self.all_sells_blocked:
            return True
        return symbol in self.symbols


def parse_exclusion_symbols(watchlist):
    """Extract the set of symbols from a get_watchlist_by_name() response.

    Raises ValueError when the response is None, which is what the robin_stocks
    request layer returns on an HTTP error. Treating that as an empty list
    would silently disable exclusion.
    """
    if watchlist is None:
        raise ValueError("exclusion watchlist response was None")
    results = watchlist.get("results") or []
    return {
        item["symbol"]
        for item in results
        if isinstance(item, dict) and item.get("symbol")
    }


def load_exclusion_policy(fetch_watchlist, list_name, enabled=True):
    """Build the exclusion policy for one scan.

    Args:
        fetch_watchlist: callable(name) -> watchlist response dict. Production
            passes rsa.get_watchlist_by_name (retry + per-process cache); tests
            pass a fake.
        list_name: name of the exclusion watchlist to read.
        enabled: value of config.use_exclusion_watchlist. When False no fetch
            happens and nothing is blocked.

    Returns:
        ExclusionPolicy. On any load failure the policy carries the exception
        and blocks all sells, so callers fail closed.
    """
    if not enabled:
        return ExclusionPolicy()
    try:
        return ExclusionPolicy(parse_exclusion_symbols(fetch_watchlist(list_name)))
    except Exception as e:
        return ExclusionPolicy(error=e)
