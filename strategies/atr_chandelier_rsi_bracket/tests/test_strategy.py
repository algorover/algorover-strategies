import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.atr_chandelier_rsi_bracket import AtrChandelierRsiBracket, AtrChandelierRsiBracketConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AtrChandelierRsiBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.3,
        )
        strategy = AtrChandelierRsiBracket(config)
        self.assertEqual(getattr(strategy.config, "atr_multiplier"), 3.0)

    def test_advance_synthetic_bars(self):
        config = AtrChandelierRsiBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.3,
        )
        strategy = AtrChandelierRsiBracket(config)
        for i in range(40):
            strategy._advance(_bar(50000.0 + i * 5.0, i + 1), trade=False)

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

    def test_bracket_stop_flatten_skips_entry_sizing(self) -> None:
        config = AtrChandelierRsiBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.3,
        )
        strategy = AtrChandelierRsiBracket(config)
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda _bar, trade=True: (False, False)
        strategy._stop_price = 99.0
        strategy._take_profit_price = 110.0
        sized: list[float] = []
        closed: list[tuple[object, dict[str, object]]] = []
        strategy._qty = lambda price: sized.append(price)
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str("100.00"),
            high=Price.from_str("101.00"),
            low=Price.from_str("90.00"),
            close=Price.from_str("100.00"),
            volume=Quantity.from_int(100),
            ts_event=1,
            ts_init=1,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(sized, [])


if __name__ == "__main__":
    unittest.main()
