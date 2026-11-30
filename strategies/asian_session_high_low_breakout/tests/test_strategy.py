from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from io import StringIO
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import decode_runtime_event
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from strategies.asian_session_high_low_breakout import __all__
from strategies.asian_session_high_low_breakout.strategy import AsianSessionBreakoutSignal
from strategies.asian_session_high_low_breakout.strategy import AsianSessionHighLowBreakoutConfig
from strategies.asian_session_high_low_breakout.strategy import AsianSessionHighLowBreakoutStrategy
from strategies.asian_session_high_low_breakout.strategy import bracket_exit_reason


class AsianSessionBreakoutSignalTest(unittest.TestCase):
    def _complete_session(self, signal: AsianSessionBreakoutSignal) -> datetime:
        start = datetime(2026, 5, 20, 19, tzinfo=timezone.utc)
        for index in range(6):
            signal.update(
                start + timedelta(hours=index),
                101.0 + index,
                99.0 - index,
                100.0,
            )
        signal.update(start + timedelta(hours=6), 102.0, 98.0, 100.0)
        return start

    def test_source_defaults_and_contrarian_directions(self) -> None:
        long_signal = AsianSessionBreakoutSignal()
        start = self._complete_session(long_signal)
        self.assertEqual(
            long_signal.update(start + timedelta(hours=9), 97.0, 93.0, 93.5),
            "LONG",
        )

        short_signal = AsianSessionBreakoutSignal()
        start = self._complete_session(short_signal)
        self.assertEqual(
            short_signal.update(start + timedelta(hours=9), 107.0, 105.0, 106.5),
            "SHORT",
        )

    def test_only_one_signal_is_emitted_per_session(self) -> None:
        signal = AsianSessionBreakoutSignal()
        start = self._complete_session(signal)
        self.assertEqual(
            signal.update(start + timedelta(hours=9), 97.0, 93.0, 93.5),
            "LONG",
        )
        self.assertIsNone(
            signal.update(start + timedelta(hours=10), 108.0, 106.0, 107.0),
        )

    def test_offset_uses_source_non_wrapping_hour_expression(self) -> None:
        signal = AsianSessionBreakoutSignal(session_end_hour=22, offset_hours=3)
        start = datetime(2026, 5, 20, 19, tzinfo=timezone.utc)
        signal.update(start, 101.0, 99.0, 100.0)
        signal.update(start + timedelta(hours=1), 102.0, 98.0, 100.0)
        self.assertIsNone(
            signal.update(start + timedelta(hours=5), 97.0, 95.0, 96.0),
        )

    def test_rejects_invalid_or_unordered_bars(self) -> None:
        signal = AsianSessionBreakoutSignal()
        now = datetime(2026, 5, 20, 19, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, "low <= close <= high"):
            signal.update(now, 100.0, 90.0, 101.0)
        signal.update(now, 100.0, 90.0, 95.0)
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            signal.update(now, 100.0, 90.0, 95.0)


class BracketExitTest(unittest.TestCase):
    def test_long_and_short_exit_levels_follow_reference_close(self) -> None:
        self.assertEqual(bracket_exit_reason("LONG", 100.0, 104.0, 99.0, 100.0, 2.0, 3.0), "TAKE_PROFIT")
        self.assertEqual(bracket_exit_reason("SHORT", 100.0, 101.0, 96.0, 100.0, 2.0, 3.0), "TAKE_PROFIT")

    def test_intrabar_path_resolves_bar_touching_both_levels(self) -> None:
        self.assertEqual(bracket_exit_reason("LONG", 102.0, 104.0, 96.0, 100.0, 3.0, 3.0), "TAKE_PROFIT")
        self.assertEqual(bracket_exit_reason("SHORT", 98.0, 104.0, 96.0, 100.0, 3.0, 3.0), "TAKE_PROFIT")


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.asian_session_high_low_breakout as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, ManagedStrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_source_defaults_via_explicit_config(self) -> None:
        config = AsianSessionHighLowBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            leverage=10.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=10.0,
        )
        self.assertEqual(config.session_start_hour, 19)
        self.assertEqual(config.session_end_hour, 1)
        self.assertEqual(config.offset_hours, 3)
        self.assertEqual(config.stop_loss_ticks, 300)
        self.assertEqual(config.take_profit_ticks, 300)
        self.assertEqual(config.max_trades, 100_000)
        self.assertTrue(issubclass(AsianSessionHighLowBreakoutConfig, ManagedStrategyConfig))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_config = AsianSessionHighLowBreakoutConfig(
            instrument_id=InstrumentId.from_str(defaults["strategy"]["instrument_id"]),
            bar_type=BarType.from_str(defaults["strategy"]["bar_type"]),
            **{
                key: value
                for key, value in defaults["strategy"].items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(strategy_config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), defaults["backtest"]["markets"][0]["bar_type"])
        self.assertEqual(defaults["backtest"]["days"], 90)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "asian_session_high_low_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "AsianSessionHighLowBreakoutStrategy")
        self.assertEqual(resolved.config_cls.__name__, "AsianSessionHighLowBreakoutConfig")


class ManagedRuntimeContractTest(unittest.TestCase):
    def test_leverage_scales_target_notional_linearly(self) -> None:
        base = capital_fraction_decision(
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=10.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        levered = capital_fraction_decision(
            initial_capital=100_000.0,
            leverage=2.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=10.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        self.assertAlmostEqual(levered.target_notional, base.target_notional * 2.0)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            leverage=10.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=10.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
        )
        with self.assertRaises(OrderSizingError) as exceeded:
            capital_fraction_decision(
                current_gross_exposure=800_000.0,
                reserved_open_order_exposure=0.0,
                **kwargs,
            )
        self.assertEqual(exceeded.exception.code.canonical_code, "order_sizing_exposure_limit_exceeded")
        with self.assertRaises(OrderSizingError) as reserved:
            capital_fraction_decision(
                current_gross_exposure=0.0,
                reserved_open_order_exposure=800_000.0,
                **kwargs,
            )
        self.assertEqual(reserved.exception.code.canonical_code, "order_sizing_exposure_limit_exceeded")

    def test_minimum_order_rejection_uses_shared_envelope(self) -> None:
        with self.assertRaises(OrderSizingError) as ctx:
            validate_order_minimums(
                quantity=0.001,
                price=100.0,
                contract_multiplier=1.0,
                min_quantity=1.0,
            )
        self.assertEqual(ctx.exception.code.canonical_code, "order_size_below_minimum")
        stream = StringIO()
        emit_order_sizing_rejection(
            strategy_slug="asian-session-high-low-breakout",
            error=ctx.exception,
            instrument_id="BTCUSDT-PERP.BINANCE",
            stream=stream,
        )
        payload = decode_runtime_event(stream.getvalue().strip())
        error = payload["error"]
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(error["code"], "order_size_below_minimum")
        self.assertEqual(error["effect"], "known_no_effect")
        self.assertFalse(error["retry_safe"])
        self.assertEqual(error["recovery"], "correct_input")

    def test_reversal_counts_open_quantity_only_to_cross_zero(self) -> None:
        self.assertEqual(
            AsianSessionHighLowBreakoutStrategy._reversal_raw_quantity(
                5.0,
                reversing=True,
                open_quantity=3.0,
            ),
            8.0,
        )
        self.assertEqual(
            AsianSessionHighLowBreakoutStrategy._reversal_raw_quantity(
                5.0,
                reversing=False,
                open_quantity=3.0,
            ),
            5.0,
        )

    def test_entry_sizing_passes_explicit_exposure_snapshot(self) -> None:
        source = Path(__file__).resolve().parents[1].joinpath("strategy.py").read_text()
        self.assertIn("sizing_snapshot", source)
        self.assertIn("current_gross_exposure=current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure=reserved_open_order_exposure", source)
        self.assertNotIn("current_gross_exposure=0", source)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)


if __name__ == "__main__":
    unittest.main()
