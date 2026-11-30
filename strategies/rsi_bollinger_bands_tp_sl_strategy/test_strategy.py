import inspect
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_bollinger_bands_tp_sl_strategy as package
from strategies.rsi_bollinger_bands_tp_sl_strategy.strategy import (
    RsiBollingerBandsTpSlStrategy,
)
from strategies.rsi_bollinger_bands_tp_sl_strategy.strategy import (
    RsiBollingerBandsTpSlStrategyConfig,
)


class RsiBollingerBandsTpSlStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(package.__name__)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(package.__name__)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [RsiBollingerBandsTpSlStrategyConfig])
        self.assertEqual(strategies, [RsiBollingerBandsTpSlStrategy])
        self.assertEqual(
            package.__all__,
            ["RsiBollingerBandsTpSlStrategy", "RsiBollingerBandsTpSlStrategyConfig"],
        )

    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = RsiBollingerBandsTpSlStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
        )

        self.assertEqual(config.rsi_length, 6)
        self.assertEqual(config.rsi_oversold, 50.0)
        self.assertEqual(config.rsi_overbought, 50.0)
        self.assertEqual(config.bollinger_length, 200)
        self.assertEqual(config.bollinger_multiplier, 2.0)
        self.assertEqual(config.take_profit_pct, 0.0)
        self.assertEqual(config.stop_loss_pct, 0.0)
        self.assertTrue(config.enable_long)
        self.assertTrue(config.enable_short)

    def test_signal_requires_simultaneous_rsi_and_band_crosses(self) -> None:
        signal = RsiBollingerBandsTpSlStrategy._cross_signals

        self.assertEqual(
            signal(
                previous_close=89.0,
                previous_lower=90.0,
                previous_upper=110.0,
                close=91.0,
                lower=90.5,
                upper=110.5,
                previous_rsi=49.0,
                rsi=51.0,
                rsi_oversold=50.0,
                rsi_overbought=50.0,
            ),
            (True, False),
        )
        self.assertEqual(
            signal(
                previous_close=89.0,
                previous_lower=90.0,
                previous_upper=110.0,
                close=91.0,
                lower=90.5,
                upper=110.5,
                previous_rsi=51.0,
                rsi=52.0,
                rsi_oversold=50.0,
                rsi_overbought=50.0,
            ),
            (False, False),
        )

    def test_sell_signal_and_persistent_direction_match_source(self) -> None:
        buy, sell = RsiBollingerBandsTpSlStrategy._cross_signals(
            previous_close=111.0,
            previous_lower=90.0,
            previous_upper=110.0,
            close=109.0,
            lower=89.5,
            upper=109.5,
            previous_rsi=51.0,
            rsi=49.0,
            rsi_oversold=50.0,
            rsi_overbought=50.0,
        )

        self.assertEqual((buy, sell), (False, True))
        self.assertEqual(
            RsiBollingerBandsTpSlStrategy._next_direction(
                current_direction=1,
                buy_signal=buy,
                sell_signal=sell,
            ),
            -1,
        )
        self.assertEqual(
            RsiBollingerBandsTpSlStrategy._next_direction(
                current_direction=-1,
                buy_signal=False,
                sell_signal=False,
            ),
            -1,
        )

    def test_take_profit_and_stop_loss_follow_inferred_bar_path(self) -> None:
        reason = RsiBollingerBandsTpSlStrategy._bar_exit_reason

        self.assertEqual(
            reason(
                direction=1,
                entry_price=100.0,
                open_price=100.5,
                high=103.0,
                low=98.0,
                take_profit_pct=2.0,
                stop_loss_pct=1.0,
            ),
            "sl",
        )
        self.assertEqual(
            reason(
                direction=-1,
                entry_price=100.0,
                open_price=100.0,
                high=101.0,
                low=97.0,
                take_profit_pct=2.0,
                stop_loss_pct=0.0,
            ),
            "tp",
        )
        self.assertIsNone(
            reason(
                direction=1,
                entry_price=100.0,
                open_price=100.0,
                high=120.0,
                low=80.0,
                take_profit_pct=0.0,
                stop_loss_pct=0.0,
            )
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        root = Path(__file__).parent
        default = json.loads((root / "configs" / "default.json").read_text())
        marketplace = json.loads((root / "marketplace.json").read_text())
        strategy = default["strategy"]
        market = default["backtest"]["markets"][0]

        config = RsiBollingerBandsTpSlStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.bollinger_length)
        self.assertEqual(default["backtest"]["days"], 90)
        self.assertFalse(default["backtest"]["download"])
        self.assertEqual(marketplace["version"], "0.0.4")


if __name__ == "__main__":
    unittest.main()
