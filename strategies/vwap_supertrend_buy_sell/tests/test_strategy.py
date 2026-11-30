from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.vwap_supertrend_buy_sell import VwapSupertrendBuySellConfig
from strategies.vwap_supertrend_buy_sell import VwapSupertrendBuySellStrategy
from strategies.vwap_supertrend_buy_sell.strategy import FmzSupertrendState
from strategies.vwap_supertrend_buy_sell.strategy import SessionVwapState
from strategies.vwap_supertrend_buy_sell.strategy import SignalState


class VwapSupertrendBuySellRulesTest(unittest.TestCase):
    def test_source_defaults_are_available_through_explicit_config(self) -> None:
        config = VwapSupertrendBuySellConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.multiplier, 2.0)
        self.assertEqual(config.stop_loss_pct, 10.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_session_vwap_uses_hl2_price_volume_and_resets_daily(self) -> None:
        state = SessionVwapState()
        self.assertEqual(state.update(1, 10.0, 2.0), 10.0)
        self.assertEqual(state.update(2, 20.0, 1.0), 40.0 / 3.0)
        self.assertEqual(state.update(SessionVwapState._DAY_NS, 30.0, 4.0), 30.0)

    def test_supertrend_waits_for_atr_and_starts_positive(self) -> None:
        state = FmzSupertrendState(period=3, multiplier=2.0)
        self.assertIsNone(state.update(11.0, 9.0, 10.0))
        self.assertIsNone(state.update(12.0, 10.0, 11.0))
        self.assertEqual(state.update(13.0, 11.0, 12.0), (8.0, 1))

    def test_signal_latches_block_repeats_until_the_opposite_signal(self) -> None:
        state = SignalState()
        signal, state = state.update(1, close=11.0, vwap=10.0)
        self.assertEqual(signal, "LONG")
        self.assertIsNone(state.update(1, close=12.0, vwap=10.0)[0])
        signal, state = state.update(-1, close=9.0, vwap=10.0)
        self.assertEqual(signal, "SHORT")
        self.assertIsNone(state.update(-1, close=8.0, vwap=10.0)[0])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        VwapSupertrendBuySellConfig(**strategy)
        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])
        self.assertTrue(strategy["bar_type"].startswith(f'{strategy["instrument_id"]}-'))
        self.assertGreater(strategy["warmup_days"], 0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.vwap_supertrend_buy_sell as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [VwapSupertrendBuySellConfig])
        self.assertEqual(strategies, [VwapSupertrendBuySellStrategy])

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "vwap_supertrend_buy_sell", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertIs(descriptor.strategy_cls, VwapSupertrendBuySellStrategy)
        self.assertIs(descriptor.config_cls, VwapSupertrendBuySellConfig)

    def test_invalid_indicator_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "ATR period"):
            FmzSupertrendState(period=0, multiplier=2.0)
        with self.assertRaisesRegex(ValueError, "ATR multiplier"):
            FmzSupertrendState(period=10, multiplier=0.0)


if __name__ == "__main__":
    unittest.main()
