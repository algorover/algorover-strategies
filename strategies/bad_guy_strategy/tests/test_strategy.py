from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.bad_guy_strategy import BadGuyStrategy
from strategies.bad_guy_strategy import BadGuyStrategyConfig
from strategies.bad_guy_strategy.strategy import BadGuySignalEngine
from strategies.bad_guy_strategy.strategy import MasanakamuraAdx
from strategies.bad_guy_strategy.strategy import SignalSnapshot


class IndicatorTest(unittest.TestCase):
    def test_masanakamura_adx_initializes_after_source_window(self) -> None:
        indicator = MasanakamuraAdx(3)
        self.assertIsNone(indicator.update(10.0, 8.0, 9.0))
        self.assertIsNone(indicator.update(11.0, 9.0, 10.0))
        result = indicator.update(12.0, 10.0, 11.0)
        self.assertIsNotNone(result)
        self.assertGreater(result[0], result[1])  # type: ignore[index]

    def test_signal_engine_is_not_ready_before_all_windows(self) -> None:
        engine = BadGuySignalEngine()
        snapshots = [engine.update(100.0 + index, 102.0 + index, 99.0 + index, 101.0 + index, 10.0) for index in range(32)]
        self.assertTrue(all(snapshot == SignalSnapshot(False, False) for snapshot in snapshots))


class StrategyContractTest(unittest.TestCase):
    def _config(self) -> BadGuyStrategyConfig:
        return BadGuyStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=10000.0,
            order_fraction=0.3,
        )

    def test_source_defaults_are_preserved(self) -> None:
        config = self._config()
        self.assertEqual(config.take_profit_long_pct, 0.7)
        self.assertEqual(config.take_profit_short_pct, 0.9)
        self.assertEqual(config.stop_loss_pct, 5.0)
        self.assertEqual(config.warmup_days, 60)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source four-hour timeframe"):
            BadGuyStrategy(
                BadGuyStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                    initial_capital=10000.0,
                    order_fraction=0.3,
                )
            )

    def test_regime_requires_an_opposite_signal_before_entry(self) -> None:
        strategy = BadGuyStrategy(self._config())
        self.assertIsNone(strategy._advance_regime(SignalSnapshot(True, False)))
        self.assertIsNone(strategy._advance_regime(SignalSnapshot(True, False)))
        self.assertEqual(strategy._advance_regime(SignalSnapshot(False, True)), OrderSide.SELL)

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy(
            "bad_guy_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, BadGuyStrategy)
        self.assertIs(descriptor.config_cls, BadGuyStrategyConfig)

    def test_fixed_source_quantity_maps_to_managed_fraction(self) -> None:
        strategy = BadGuyStrategy(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            quantity = strategy._entry_quantity(100.0)

        self.assertEqual(quantity.as_double(), 30.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 3_000.0)
        self.assertEqual(payload["context"]["order_fraction"], 0.3)


class ExposureRejectTests(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=10000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=10000.0,
                current_gross_exposure=7001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=10000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=10000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=7001.0,
            )


if __name__ == "__main__":
    unittest.main()
