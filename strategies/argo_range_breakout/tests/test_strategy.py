from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from strategies.argo_range_breakout import __all__
from strategies.argo_range_breakout.strategy import ArgoChannel
from strategies.argo_range_breakout.strategy import ArgoRangeBreakout
from strategies.argo_range_breakout.strategy import ArgoRangeBreakoutConfig
from strategies.argo_range_breakout.strategy import protective_exit


class ArgoChannelTest(unittest.TestCase):
    def test_requires_previous_full_channel_for_cross(self) -> None:
        channel = ArgoChannel(length=3, deviation=2.0, past_bars=1)
        self.assertIsNone(channel.update(100.0, 90.0, 95.0))
        self.assertIsNone(channel.update(101.0, 91.0, 96.0))
        self.assertIsNone(channel.update(102.0, 92.0, 97.0))
        self.assertIsNotNone(channel.update(110.0, 93.0, 109.0))

    def test_buy_and_sell_keep_source_direction(self) -> None:
        buy_channel = ArgoChannel(length=2, deviation=2.0, past_bars=1)
        buy_channel.update(100.0, 90.0, 97.0)
        buy_channel.update(100.0, 90.0, 99.0)
        buy = buy_channel.update(110.0, 95.0, 110.0)
        self.assertIsNotNone(buy)
        assert buy is not None
        self.assertEqual(buy.side, "BUY")
        self.assertAlmostEqual(buy.upper_limit, 109.78)

        sell_channel = ArgoChannel(length=2, deviation=2.0, past_bars=1)
        sell_channel.update(110.0, 100.0, 103.0)
        sell_channel.update(110.0, 100.0, 101.0)
        sell = sell_channel.update(105.0, 90.0, 90.0)
        self.assertIsNotNone(sell)
        assert sell is not None
        self.assertEqual(sell.side, "SELL")
        self.assertAlmostEqual(sell.lower_limit, 90.18036072144288)

    def test_lagged_extreme_cross_closes_matching_side(self) -> None:
        long_channel = ArgoChannel(length=3, deviation=2.0, past_bars=1)
        long_channel.update(100.0, 90.0, 99.0)
        long_channel.update(110.0, 91.0, 100.0)
        long_channel.update(100.0, 92.0, 99.0)
        long_signal = long_channel.update(120.0, 93.0, 100.0)
        self.assertIsNotNone(long_signal)
        assert long_signal is not None
        self.assertTrue(long_signal.close_long)

        short_channel = ArgoChannel(length=3, deviation=2.0, past_bars=1)
        short_channel.update(110.0, 100.0, 101.0)
        short_channel.update(109.0, 90.0, 100.0)
        short_channel.update(108.0, 100.0, 101.0)
        short_signal = short_channel.update(107.0, 80.0, 100.0)
        self.assertIsNotNone(short_signal)
        assert short_signal is not None
        self.assertTrue(short_signal.close_short)


class ProtectiveExitTest(unittest.TestCase):
    def test_default_target_is_disabled_and_stop_uses_ticks(self) -> None:
        should_exit, favorable = protective_exit(
            "LONG",
            100.0,
            100.0,
            108.0,
            96.0,
            0.01,
            trailing_input=0,
        )
        self.assertFalse(should_exit)
        self.assertEqual(favorable, 108.0)
        should_exit, _ = protective_exit(
            "LONG",
            100.0,
            100.0,
            101.0,
            91.0,
            0.01,
            trailing_input=0,
        )
        self.assertTrue(should_exit)

    def test_trailing_stop_tracks_favorable_extreme_for_both_sides(self) -> None:
        long_exit, long_peak = protective_exit("LONG", 100.0, 102.0, 105.0, 100.9, 0.01)
        self.assertTrue(long_exit)
        self.assertEqual(long_peak, 105.0)
        short_exit, short_trough = protective_exit("SHORT", 100.0, 98.0, 102.1, 95.0, 0.01)
        self.assertTrue(short_exit)
        self.assertEqual(short_trough, 95.0)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.argo_range_breakout as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_default_config_and_marketplace_version(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        self.assertEqual(defaults["strategy"]["length"], 16)
        self.assertEqual(defaults["strategy"]["target_input"], 0)
        self.assertEqual(defaults["strategy"]["stop_input"], 90)
        self.assertEqual(defaults["strategy"]["trailing_input"], 40)
        self.assertEqual(defaults["strategy"]["max_hold_bars"], 168)

    def test_max_hold_flattens_reduce_only(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import PropertyMock, patch

        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        strategy = ArgoRangeBreakout(
            ArgoRangeBreakoutConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                length=2,
                past_bars=1,
                max_hold_bars=1,
                initial_capital=100000,
                order_fraction=0.05,
            )
        )
        strategy.instrument = SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01))
        strategy._has_pending_orders = lambda: False
        strategy.channel.update = lambda high, low, close: SimpleNamespace(
            side=None, close_long=False, close_short=False, upper_limit=0.0, lower_limit=0.0
        )
        strategy._entry_price = 100.0
        strategy._favorable_price = 100.0
        strategy._tracked_side = "LONG"
        strategy._hold_bars = 0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        price = Price.from_str("100.00")
        bar = Bar(
            bar_type=bar_type,
            open=price,
            high=price,
            low=price,
            close=price,
            volume=Quantity.from_str("1"),
            ts_event=2,
            ts_init=2,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy._process_bar(bar, allow_orders=True)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertIsNone(strategy._entry_price)



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=10.0,
                order_fraction=0.05,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=10.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=950001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=10.0,
                order_fraction=0.05,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=10.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=950001.0,
            )

if __name__ == "__main__":
    unittest.main()
