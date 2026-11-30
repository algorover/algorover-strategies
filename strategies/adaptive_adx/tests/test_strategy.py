from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adaptive_adx import __all__
from strategies.adaptive_adx.strategy import AdaptiveAdxStrategy
from strategies.adaptive_adx.strategy import AdaptiveAdxStrategyConfig
from strategies.adaptive_adx.strategy import SourceDirectionalIndex
from strategies.adaptive_adx.strategy import source_signal


class SourceDirectionalIndexTest(unittest.TestCase):
    def test_recursive_values_and_adx_match_source_formula(self) -> None:
        indicator = SourceDirectionalIndex(length=2)
        indicator.update(high=10.0, low=8.0, close=9.0)
        indicator.update(high=9.0, low=6.0, close=7.0)

        self.assertAlmostEqual(indicator.plus_di or 0.0, 62.5)
        self.assertAlmostEqual(indicator.minus_di or 0.0, 25.0)
        self.assertAlmostEqual(indicator.adx or 0.0, 71.42857142857143)

    def test_reset_restores_first_bar_history(self) -> None:
        indicator = SourceDirectionalIndex(length=2)
        indicator.update(high=10.0, low=8.0, close=9.0)
        indicator.reset()
        indicator.update(high=10.0, low=8.0, close=9.0)

        self.assertEqual(indicator.plus_di, 100.0)
        self.assertEqual(indicator.minus_di, 0.0)
        self.assertIsNone(indicator.adx)


class SourceSignalTest(unittest.TestCase):
    def test_adx_between_di_values_selects_long(self) -> None:
        self.assertEqual(source_signal(40.0, 10.0, 25.0, 10.0, 10.0), 1)

    def test_adx_between_di_values_selects_short(self) -> None:
        self.assertEqual(source_signal(10.0, 40.0, 25.0, 10.0, 10.0), -1)

    def test_gap_threshold_blocks_entry(self) -> None:
        self.assertEqual(source_signal(30.0, 10.0, 25.0, 10.0, 10.0), 0)

    def test_adx_outside_di_range_blocks_entry(self) -> None:
        self.assertEqual(source_signal(40.0, 30.0, 20.0, 5.0, 5.0), 0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_preserved_by_explicit_config(self) -> None:
        config = AdaptiveAdxStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            initial_capital=50_000,
            leverage=10.0,
            order_fraction=0.30,
        )

        self.assertEqual(config.length, 14)
        self.assertEqual(config.threshold, 20.0)
        self.assertEqual(config.long_difference, 10.0)
        self.assertEqual(config.short_difference, 10.0)
        self.assertEqual(config.initial_capital, 50_000)
        self.assertEqual(config.leverage, 10.0)
        self.assertEqual(config.order_fraction, 0.30)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = AdaptiveAdxStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            length=strategy["length"],
            threshold=strategy["threshold"],
            long_difference=strategy["long_difference"],
            short_difference=strategy["short_difference"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
            stop_loss_pct=strategy["stop_loss_pct"],
            max_hold_bars=strategy["max_hold_bars"],
        )

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.length)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [AdaptiveAdxStrategy, AdaptiveAdxStrategyConfig]

        self.assertEqual(
            __all__,
            ["AdaptiveAdxStrategy", "AdaptiveAdxStrategyConfig"],
        )
        self.assertEqual(sum(issubclass(item, ManagedStrategyConfig) for item in exported), 1)
        self.assertEqual(sum(issubclass(item, Strategy) for item in exported), 1)

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "adaptive_adx",
            strategies_root=Path(__file__).parents[2],
        )

        self.assertIs(descriptor.strategy_cls, AdaptiveAdxStrategy)
        self.assertIs(descriptor.config_cls, AdaptiveAdxStrategyConfig)

    def test_reversal_quantity_separates_new_target_from_cross_zero_exit(self) -> None:
        self.assertEqual(
            AdaptiveAdxStrategy._reversal_raw_quantity(5.0, -1, 1, 3.0),
            8.0,
        )
        self.assertEqual(
            AdaptiveAdxStrategy._reversal_raw_quantity(5.0, 0, 1, 3.0),
            5.0,
        )
        self.assertEqual(
            AdaptiveAdxStrategy._reversal_raw_quantity(5.0, 1, 1, 3.0),
            5.0,
        )

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import PropertyMock, patch

        from nautilus_trader.model.data import Bar
        from nautilus_trader.model.objects import Price, Quantity

        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        strategy = AdaptiveAdxStrategy(
            AdaptiveAdxStrategyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                initial_capital=50_000,
                leverage=10.0,
                order_fraction=0.30,
                stop_loss_pct=5.0,
                max_hold_bars=100,
                trade_start_ns=1,
            ),
        )
        strategy.instrument = object()
        strategy.directional_index.adx = 25.0
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        closed: list[tuple[object, dict[str, object]]] = []
        cancelled: list[object] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        strategy.cancel_all_orders = lambda instrument_id: cancelled.append(instrument_id)
        ts = 86_400_000_000_000
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str("94.00"),
            high=Price.from_str("94.00"),
            low=Price.from_str("94.00"),
            close=Price.from_str("94.00"),
            volume=Quantity.from_str("1.0"),
            ts_event=ts,
            ts_init=ts,
        )
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy._process_bar(bar, allow_orders=True)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(cancelled, [strategy.config.instrument_id])
        self.assertEqual(strategy._entry_price, 0.0)


if __name__ == "__main__":
    unittest.main()
