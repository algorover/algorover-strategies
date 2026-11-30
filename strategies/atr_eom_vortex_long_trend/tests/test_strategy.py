from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.atr_eom_vortex_long_trend.strategy import AtrEomVortexLongTrend
from strategies.atr_eom_vortex_long_trend.strategy import AtrEomVortexLongTrendConfig
from strategies.atr_eom_vortex_long_trend.strategy import _AtrEomVortexSignals
from strategies.atr_eom_vortex_long_trend.strategy import _signal_direction


class AtrEomVortexLongTrendTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = AtrEomVortexLongTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_length=10,
            ema_atr_length=5,
            eom_length=10,
            vortex_length=10,
            initial_capital=100000,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            warmup_days=20,
        )
        self.assertEqual(config.atr_length, 10)
        self.assertEqual(config.ema_atr_length, 5)
        self.assertEqual(config.eom_length, 10)
        self.assertEqual(config.vortex_length, 10)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package = Path(__file__).resolve().parents[1]
        payload = json.loads((package / "configs" / "default.json").read_text())
        config = AtrEomVortexLongTrendConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_the_strategy_pair(self) -> None:
        descriptor = resolve_strategy("atr_eom_vortex_long_trend", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, AtrEomVortexLongTrend)
        self.assertIs(descriptor.config_cls, AtrEomVortexLongTrendConfig)

    def test_signal_direction_preserves_long_only_entry_and_inverse_exit(self) -> None:
        self.assertEqual(_signal_direction(12.0, 10.0, 0.5, 1.1), (True, False))
        self.assertEqual(_signal_direction(8.0, 10.0, -0.5, 0.9), (False, True))
        self.assertEqual(_signal_direction(12.0, 10.0, -0.5, 1.1), (False, False))

    def test_indicator_warmup_requires_the_atr_ema_chain(self) -> None:
        signals = _AtrEomVortexSignals(atr_length=3, ema_atr_length=2, eom_length=2, vortex_length=2)
        bars = [
            (10.0, 8.0, 9.0, 100.0),
            (11.0, 9.0, 10.0, 100.0),
            (12.0, 10.0, 11.0, 100.0),
        ]
        for bar in bars:
            snapshot = signals.update(*bar)
            self.assertFalse(snapshot.ready)
        snapshot = signals.update(13.0, 11.0, 12.0, 100.0)
        self.assertTrue(snapshot.ready)
        self.assertIsNotNone(snapshot.atr)
        self.assertIsNotNone(snapshot.ema_atr)
        self.assertIsNotNone(snapshot.eom)
        self.assertIsNotNone(snapshot.average_vortex)

    def test_reset_clears_all_indicator_warmup(self) -> None:
        signals = _AtrEomVortexSignals(2, 2, 2, 2)
        for price in (10.0, 11.0, 12.0):
            signals.update(price + 1.0, price - 1.0, price, 100.0)
        signals.reset()
        snapshot = signals.update(11.0, 9.0, 10.0, 100.0)
        self.assertFalse(snapshot.ready)

    def test_all_python_sources_are_ascii_only(self) -> None:
        package = Path(__file__).resolve().parents[1]
        for source_path in package.rglob("*.py"):
            source = source_path.read_text()
            self.assertTrue(source.isascii(), source_path)



class ExposureSizingTest(unittest.TestCase):
    def _reject_kwargs(self, *, current_gross_exposure: float, reserved_open_order_exposure: float) -> dict[str, float]:
        defaults = json.loads((Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text())["strategy"]
        equity = float(defaults["initial_capital"])
        leverage = float(defaults["leverage"])
        order_fraction = float(defaults["order_fraction"])
        max_total_exposure_fraction = float(defaults["max_total_exposure_fraction"])
        max_equivalent_leverage = float(defaults["max_equivalent_leverage"])
        return {
            "initial_capital": equity,
            "leverage": leverage,
            "order_fraction": order_fraction,
            "max_total_exposure_fraction": max_total_exposure_fraction,
            "max_equivalent_leverage": max_equivalent_leverage,
            "price": 100.0,
            "current_equity": equity,
            "current_gross_exposure": current_gross_exposure,
            "reserved_open_order_exposure": reserved_open_order_exposure,
        }

    def _overflow_exposure(self) -> float:
        defaults = json.loads((Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text())["strategy"]
        equity = float(defaults["initial_capital"])
        leverage = float(defaults["leverage"])
        order_fraction = float(defaults["order_fraction"])
        max_equivalent_leverage = float(defaults["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * leverage * order_fraction
        return exposure_cap - order_notional + 1.0

    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        overflow = self._overflow_exposure()
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **self._reject_kwargs(
                    current_gross_exposure=overflow,
                    reserved_open_order_exposure=0.0,
                )
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        overflow = self._overflow_exposure()
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **self._reject_kwargs(
                    current_gross_exposure=0.0,
                    reserved_open_order_exposure=overflow,
                )
            )

if __name__ == "__main__":
    unittest.main()
