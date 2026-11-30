from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.btc_usdt_perp_bot.strategy import BtcUsdtPerpBot
from strategies.btc_usdt_perp_bot.strategy import BtcUsdtPerpBotConfig
from strategies.btc_usdt_perp_bot.strategy import SignalFlags
from strategies.btc_usdt_perp_bot.strategy import signal_direction


def flags(**changes: bool) -> SignalFlags:
    """Build a complete bullish signal and replace selected fields."""
    values = {
        "adx_up": True,
        "adx_down": False,
        "volume": True,
        "sar_up": True,
        "sar_down": False,
        "rsi_long": True,
        "rsi_short": True,
        "macd_up": True,
        "macd_down": False,
        "delta_up": True,
        "delta_down": False,
        "ma_up": True,
        "ma_down": False,
        "ma_speed_up": True,
        "ma_speed_down": False,
        "twap_up": True,
        "jma_up": True,
        "jma_down": False,
        "range_up": True,
        "range_down": False,
        "momentum_up": True,
        "momentum_down": False,
    }
    values.update(changes)
    return SignalFlags(**values)


class SignalRulesTest(unittest.TestCase):
    def test_long_requires_every_original_filter(self) -> None:
        self.assertEqual(signal_direction(flags()), "LONG")
        self.assertIsNone(signal_direction(flags(volume=False)))

    def test_short_does_not_require_twap_bearish_filter(self) -> None:
        bearish = flags(
            adx_up=False,
            adx_down=True,
            sar_up=False,
            sar_down=True,
            macd_up=False,
            macd_down=True,
            delta_up=False,
            delta_down=True,
            ma_up=False,
            ma_down=True,
            ma_speed_up=False,
            ma_speed_down=True,
            twap_up=True,
            jma_up=False,
            jma_down=True,
            range_up=False,
            range_down=True,
            momentum_up=False,
            momentum_down=True,
        )
        self.assertEqual(signal_direction(bearish), "SHORT")

    def test_invalid_macd_periods_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "macd_fast_length"):
            BtcUsdtPerpBot(
                BtcUsdtPerpBotConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                    initial_capital=100000.0,
                    order_fraction=1.0,
                    max_total_exposure_fraction=1.0,
                    max_equivalent_leverage=1.0,
                    macd_fast_length=50,
                    macd_slow_length=25,
                )
            )

    def test_managed_sizing_preserves_full_equity_target_and_emits_event(self) -> None:
        strategy = BtcUsdtPerpBot(
            BtcUsdtPerpBotConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=1.0,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with patch("strategies.btc_usdt_perp_bot.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)), redirect_stdout(output):
            quantity = strategy._position_quantity(50000.0)
        self.assertAlmostEqual(quantity.as_double(), 2.0)
        self.assertIn('"event":"order_sizing.approved"', output.getvalue())

    def test_source_bar_must_divide_45_minutes(self) -> None:
        with self.assertRaisesRegex(ValueError, "divide the source 45-minute timeframe"):
            BtcUsdtPerpBot(
                BtcUsdtPerpBotConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                    initial_capital=100000.0,
                    order_fraction=1.0,
                    max_total_exposure_fraction=1.0,
                    max_equivalent_leverage=1.0,
                )
            )


if __name__ == "__main__":
    unittest.main()
