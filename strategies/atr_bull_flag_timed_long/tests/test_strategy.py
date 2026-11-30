import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.atr_bull_flag_timed_long import AtrBullFlagTimedLong, AtrBullFlagTimedLongConfig


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = AtrBullFlagTimedLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100_000,
            order_fraction=0.3,
        )
        self.strategy = AtrBullFlagTimedLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.exit_after_bars, 6)

    def test_advance_numeric_path(self) -> None:
        prices = [
            (100.0, 101.0, 99.0, 100.5),
            (100.5, 102.0, 100.0, 101.5),
            (101.5, 103.0, 101.0, 102.5),
            (102.5, 104.0, 102.0, 103.5),
            (103.5, 105.0, 103.0, 104.5),
            (104.5, 106.0, 104.0, 105.5),
            (105.5, 107.0, 105.0, 106.5),
            (106.5, 108.0, 106.0, 107.5),
            (107.5, 109.0, 107.0, 108.5),
            (108.5, 110.0, 108.0, 109.5),
            (109.5, 111.0, 109.0, 110.5),
            (110.5, 112.0, 110.0, 111.5),
            (111.5, 113.0, 111.0, 112.5),
            (112.5, 114.0, 112.0, 113.5),
            (113.5, 115.0, 113.0, 114.5),
        ]
        for idx, (o, h, l, c) in enumerate(prices, start=1):
            result = self.strategy._advance(_bar(self.bar_type, o, h, l, c, idx), trade=False)
            self.assertIsInstance(result, bool)

    def test_leverage_scales_target_notional(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
            max_equivalent_leverage=5.0,
        )
        one = capital_fraction_decision(leverage=1.0, **kwargs)
        two = capital_fraction_decision(leverage=2.0, **kwargs)
        self.assertEqual(two.target_notional, one.target_notional * 2)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            max_equivalent_leverage=1.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=80_000.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=80_000.0, **kwargs)

    def test_timed_exit_skips_entry_sizing(self) -> None:
        strategy = self.strategy
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda _bar, trade=True: False
        strategy._bars_since_bull_flag = 6
        sized: list[float] = []
        closed: list[tuple[object, dict[str, object]]] = []
        strategy._qty = lambda price: sized.append(price)
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(self.bar_type, 100.0, 101.0, 99.0, 100.5, 1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(sized, [])


if __name__ == "__main__":
    unittest.main()
