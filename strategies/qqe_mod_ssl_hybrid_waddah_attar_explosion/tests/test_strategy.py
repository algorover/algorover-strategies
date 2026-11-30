from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.qqe_mod_ssl_hybrid_waddah_attar_explosion.strategy import (
    QqeModSslHybridWaddahAttarExplosionConfig,
)
from strategies.qqe_mod_ssl_hybrid_waddah_attar_explosion.strategy import entry_direction
from strategies.qqe_mod_ssl_hybrid_waddah_attar_explosion.strategy import risk_quantity
from strategies.qqe_mod_ssl_hybrid_waddah_attar_explosion.strategy import should_exit


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = QqeModSslHybridWaddahAttarExplosionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            swing_length=10,
            account_risk_percent=2.0,
            qqe_rsi_length=6,
            qqe_rsi_smoothing=6,
            qqe_factor=3.0,
            qqe_threshold=3.0,
            qqe_bb_length=50,
            qqe_bb_multiplier=0.35,
            qqe2_rsi_length=6,
            qqe2_rsi_smoothing=5,
            qqe2_factor=1.61,
            qqe2_threshold=3.0,
            baseline_length=60,
            exit_length=15,
            base_channel_multiplier=0.2,
            wae_sensitivity=180,
            wae_fast_length=20,
            wae_slow_length=40,
            wae_channel_length=20,
            wae_bb_multiplier=2.0,
            warmup_days=30,
        )
        self.assertEqual(config.swing_length, 10)
        self.assertEqual(config.wae_sensitivity, 180)

    def test_entry_requires_three_matching_gates(self) -> None:
        self.assertEqual(
            entry_direction(
                qqe_buy=True,
                qqe_sell=False,
                ssl_buy=True,
                ssl_sell=False,
                wae_buy=True,
                wae_sell=False,
            ),
            OrderSide.BUY,
        )
        self.assertIsNone(
            entry_direction(
                qqe_buy=True,
                qqe_sell=False,
                ssl_buy=False,
                ssl_sell=False,
                wae_buy=True,
                wae_sell=False,
            )
        )

    def test_risk_quantity_matches_swing_stop_risk(self) -> None:
        self.assertAlmostEqual(
            risk_quantity(
                equity=1000.0,
                risk_percent=2.0,
                entry_price=100.0,
                stop_price=95.0,
                multiplier=1.0,
            ),
            4.0,
        )
        self.assertIsNone(
            risk_quantity(
                equity=1000.0,
                risk_percent=2.0,
                entry_price=100.0,
                stop_price=100.0,
                multiplier=1.0,
            )
        )

    def test_ssl_exit_only_takes_profit_but_stop_always_exits(self) -> None:
        self.assertTrue(
            should_exit(
                is_long=True,
                high=106.0,
                low=101.0,
                close=105.0,
                entry_price=100.0,
                stop_price=90.0,
                ssl_exit_up=False,
                ssl_exit_down=True,
            )
        )
        self.assertFalse(
            should_exit(
                is_long=True,
                high=99.0,
                low=96.0,
                close=98.0,
                entry_price=100.0,
                stop_price=90.0,
                ssl_exit_up=False,
                ssl_exit_down=True,
            )
        )
        self.assertTrue(
            should_exit(
                is_long=False,
                high=111.0,
                low=99.0,
                close=105.0,
                entry_price=100.0,
                stop_price=110.0,
                ssl_exit_up=False,
                ssl_exit_down=False,
            )
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = QqeModSslHybridWaddahAttarExplosionConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "qqe_mod_ssl_hybrid_waddah_attar_explosion"
        , strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "QqeModSslHybridWaddahAttarExplosion",
        )
        self.assertIs(descriptor.config_cls, QqeModSslHybridWaddahAttarExplosionConfig)


if __name__ == "__main__":
    unittest.main()
