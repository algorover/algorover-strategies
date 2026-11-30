from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adx_macd_confluence import AdxMacdConfluence
from strategies.adx_macd_confluence import AdxMacdConfluenceConfig
from strategies.adx_macd_confluence.strategy import _Dmi
from strategies.adx_macd_confluence.strategy import _Ema
from strategies.adx_macd_confluence.strategy import stop_triggered
from strategies.adx_macd_confluence.strategy import trade_state


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class AdxMacdConfluenceTests(unittest.TestCase):
    def test_fmz_numeric_defaults_construct(self) -> None:
        config = AdxMacdConfluenceConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            adx_length=14,
            adx_smoothing=10,
            macd_fast=12,
            macd_slow=26,
            macd_signal=9,
            stop_loss_price=100.0,
            warmup_days=40,
        )
        strategy = AdxMacdConfluence(config)
        self.assertEqual(strategy.config.adx_length, 14)
        self.assertEqual(strategy.config.macd_slow, 26)
        self.assertEqual(float(strategy.config.stop_loss_price), 100.0)

    def test_trade_state_follows_directional_and_macd_agreement(self) -> None:
        self.assertEqual(trade_state(0, 25.0, 15.0, 2.0, 1.0), 1)
        self.assertEqual(trade_state(1, 10.0, 20.0, -2.0, -1.0), -1)
        self.assertEqual(trade_state(-1, 25.0, 15.0, -2.0, -1.0), -1)
        self.assertEqual(trade_state(1, 20.0, 20.0, 1.0, 1.0), 1)

    def test_absolute_one_bar_stop_is_strict(self) -> None:
        self.assertTrue(
            stop_triggered(
                trade=1,
                close=99.0,
                previous_close=200.0,
                stop_loss_price=100.0,
            ),
        )
        self.assertFalse(
            stop_triggered(
                trade=1,
                close=100.0,
                previous_close=200.0,
                stop_loss_price=100.0,
            ),
        )
        self.assertTrue(
            stop_triggered(
                trade=-1,
                close=301.0,
                previous_close=200.0,
                stop_loss_price=100.0,
            ),
        )

    def test_indicator_states_initialize(self) -> None:
        ema = _Ema(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

        dmi = _Dmi(length=3, smoothing=2)
        values = [
            dmi.update(11.0 + index, 9.0 + index, 10.0 + index)
            for index in range(6)
        ]
        self.assertIsNotNone(values[3])
        assert values[4] is not None
        self.assertGreater(values[4].plus_di, values[4].minus_di)
        self.assertIsNotNone(values[4].adx)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = AdxMacdConfluenceConfig(**values)
        strategy = AdxMacdConfluence(config)
        self.assertEqual(strategy.config.instrument_id, values["instrument_id"])
        self.assertEqual(strategy.config.bar_type, values["bar_type"])
        self.assertLess(strategy.config.macd_fast, strategy.config.macd_slow)
        self.assertGreaterEqual(
            strategy.config.warmup_days,
            strategy.config.macd_slow + strategy.config.macd_signal,
        )

    def test_discovery_resolves_exact_exports(self) -> None:
        resolved = resolve_strategy("adx_macd_confluence", strategies_root=Path(__file__).parents[2])
        self.assertIs(resolved.strategy_cls, AdxMacdConfluence)
        self.assertIs(resolved.config_cls, AdxMacdConfluenceConfig)


if __name__ == "__main__":
    unittest.main()
