import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ac_stoch_divergence_bracket_flip import (
    AcStochDivergenceBracketFlip,
    AcStochDivergenceBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = (index + 1) * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AcStochDivergenceBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100_000,
            order_fraction=0.30,
        )
        self.assertEqual(AcStochDivergenceBracketFlip(config).config.take_profit_pct, 0.2)

    def test_advance_smoke(self):
        strategy = AcStochDivergenceBracketFlip(
            AcStochDivergenceBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
                ao_slow_length=10,
            ),
        )
        for i in range(50):
            strategy._advance(_bar(50000.0 + i * 10, i), trade=False)

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        strategy = AcStochDivergenceBracketFlip(
            AcStochDivergenceBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (False, False)
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        strategy._stop_price = 99.0
        strategy._take_profit_price = 110.0
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._stop_price, 0.0)
        self.assertEqual(strategy._take_profit_price, 0.0)

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        strategy = AcStochDivergenceBracketFlip(
            AcStochDivergenceBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (False, False)
        strategy._hold_bars = 2
        strategy._stop_price = 90.0
        strategy._take_profit_price = 110.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._hold_bars, 0)
        self.assertEqual(strategy._stop_price, 0.0)


if __name__ == "__main__":
    unittest.main()
