import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from strategies.atr_amplitude_grid_long import AtrAmplitudeGridLong, AtrAmplitudeGridLongConfig


BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _config(**overrides) -> AtrAmplitudeGridLongConfig:
    values = {
        "instrument_id": InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100_000,
        "order_fraction": 0.3,
        "leverage": 1.0,
        "max_total_exposure_fraction": 1.0,
        "max_equivalent_leverage": 1.0,
    }
    values.update(overrides)
    return AtrAmplitudeGridLongConfig(**values)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        strategy = AtrAmplitudeGridLong(_config())
        self.assertEqual(strategy.config.atr_length, 6)
        self.assertEqual(strategy.config.order_fraction, 0.3)

    def test_entry_zone_excludes_stop_band(self) -> None:
        strategy = AtrAmplitudeGridLong(_config(atr_length=3))
        close = 2000.0
        for index in range(5):
            close += 10.0
            bar = Bar(
                bar_type=BAR_TYPE,
                open=Price.from_str(f"{close - 5:.2f}"),
                high=Price.from_str(f"{close + 20:.2f}"),
                low=Price.from_str(f"{close - 20:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        levels = strategy._advance(
            Bar(
                bar_type=BAR_TYPE,
                open=Price.from_str("2045.00"),
                high=Price.from_str("2060.00"),
                low=Price.from_str("2000.00"),
                close=Price.from_str("2005.00"),
                volume=Quantity.from_str("100"),
                ts_event=99,
                ts_init=99,
            ),
            trade=False,
        )
        self.assertIsNotNone(levels)
        p3 = levels["p3"]
        p4 = levels["p4"]
        self.assertLess(p4, 2005.0)
        self.assertLess(2005.0, p3)

    def test_advance_numeric_path(self) -> None:
        strategy = AtrAmplitudeGridLong(_config(atr_length=3))
        close = 2000.0
        for index in range(10):
            close += 10.0
            bar = Bar(
                bar_type=BAR_TYPE,
                open=Price.from_str(f"{close - 5:.2f}"),
                high=Price.from_str(f"{close + 20:.2f}"),
                low=Price.from_str(f"{close - 20:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index >= 3:
                self.assertIsNotNone(result)
                self.assertIn("p3", result)

    def test_p4_stop_closes_reduce_only_long(self) -> None:
        strategy = AtrAmplitudeGridLong(_config())
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: {"p2": 120.0, "p3": 95.0, "p4": 90.0}
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        bar = Bar(
            bar_type=BAR_TYPE,
            open=Price.from_str("89.00"),
            high=Price.from_str("89.00"),
            low=Price.from_str("89.00"),
            close=Price.from_str("89.00"),
            volume=Quantity.from_str("1"),
            ts_event=1,
            ts_init=1,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=80000.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=80000.0, **kwargs)

    def test_leverage_scales_target_notional(self) -> None:
        base = capital_fraction_decision(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        leveraged = capital_fraction_decision(
            initial_capital=100000.0,
            leverage=2.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        self.assertEqual(base.target_notional, 30000.0)
        self.assertEqual(leveraged.target_notional, 60000.0)


if __name__ == "__main__":
    unittest.main()
