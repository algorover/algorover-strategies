from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_statistical_arbitrage.strategy import LotBook
from strategies.rsi_statistical_arbitrage.strategy import RsiAtrSignal
from strategies.rsi_statistical_arbitrage.strategy import RsiStatisticalArbitrageConfig


class SignalTest(unittest.TestCase):
    def test_entry_uses_rsi_acceleration_and_previous_ceiling(self) -> None:
        signal = RsiAtrSignal(
            rsi_period=2,
            atr_period=2,
            minimum_records=4,
            entry_rsi_change=1.0,
            entry_previous_ceiling=65.0,
            exit_rsi_level=60.0,
        )
        self.assertEqual(signal.update(high=101.0, low=99.0, close=100.0)[:2], (False, False))
        self.assertEqual(signal.update(high=100.0, low=98.0, close=99.0)[:2], (False, False))
        self.assertEqual(signal.update(high=99.0, low=97.0, close=98.0)[:2], (False, False))
        enter, exit_long, atr = signal.update(high=102.0, low=98.0, close=101.0)
        self.assertTrue(enter)
        self.assertTrue(exit_long)
        self.assertIsNotNone(atr)

    def test_minimum_record_gate_matches_fmz_history_requirement(self) -> None:
        signal = RsiAtrSignal(
            rsi_period=2,
            atr_period=2,
            minimum_records=5,
            entry_rsi_change=1.0,
            entry_previous_ceiling=65.0,
            exit_rsi_level=60.0,
        )
        signal.update(high=101.0, low=99.0, close=100.0)
        signal.update(high=100.0, low=98.0, close=99.0)
        signal.update(high=99.0, low=97.0, close=98.0)
        enter, exit_long, _ = signal.update(high=102.0, low=98.0, close=101.0)
        self.assertEqual((enter, exit_long), (False, False))


class LotBookTest(unittest.TestCase):
    def test_each_layer_keeps_its_own_atr_stop_and_partial_exit(self) -> None:
        book = LotBook()
        first = book.add(quantity=2.0, entry_price=100.0, atr=10.0)
        second = book.add(quantity=3.0, entry_price=110.0, atr=5.0)
        self.assertEqual(book.stopped_ids(100.0), (second.lot_id,))
        book.reduce((first.lot_id, second.lot_id), 2.5)
        self.assertEqual(len(book.lots), 1)
        self.assertAlmostEqual(book.lots[0].quantity, 2.5)
        self.assertEqual(book.lots[0].lot_id, second.lot_id)


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = RsiStatisticalArbitrageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            managed_assets=1.0,
            risk_fraction=0.01,
            max_positions=4,
            atr_period=20,
            rsi_period=6,
            minimum_records=51,
            entry_rsi_change=1.0,
            entry_previous_ceiling=65.0,
            exit_rsi_level=60.0,
            add_atr_multiple=0.5,
            balance_usage_fraction=0.95,
        )
        self.assertEqual(config.managed_assets, 1.0)
        self.assertEqual(config.max_positions, 4)
        self.assertEqual(config.atr_period, 20)
        self.assertEqual(config.rsi_period, 6)
        self.assertEqual(config.entry_rsi_change, 1.0)
        self.assertEqual(config.entry_previous_ceiling, 65.0)
        self.assertEqual(config.exit_rsi_level, 60.0)
        self.assertEqual(config.add_atr_multiple, 0.5)
        self.assertEqual(config.balance_usage_fraction, 0.95)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = RsiStatisticalArbitrageConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.signal_bar_spec, "1-MINUTE-LAST-EXTERNAL")
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.minimum_records)
        self.assertLessEqual(config.balance_usage_fraction, 1.0)

    def test_local_discovery_resolves_public_classes(self) -> None:
        descriptor = resolve_strategy("rsi_statistical_arbitrage", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, RsiStatisticalArbitrageConfig)
        self.assertEqual(descriptor.strategy_cls.__name__, "RsiStatisticalArbitrage")


if __name__ == "__main__":
    unittest.main()
