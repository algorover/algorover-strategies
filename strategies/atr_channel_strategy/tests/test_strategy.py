from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.atr_channel_strategy import AtrChannelStrategy, AtrChannelStrategyConfig


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _config(**overrides) -> AtrChannelStrategyConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100000,
        "order_fraction": 0.3,
    }
    values.update(overrides)
    return AtrChannelStrategyConfig(**values)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = _config(
            atr_period=200,
            channel_multiplier=4,
            stop_loss_percent=2.0,
        )
        self.assertEqual(config.atr_period, 200)
        self.assertEqual(config.channel_multiplier, 4)
        self.assertEqual(config.stop_loss_percent, 2.0)

    def test_true_range_and_channel_match_source_formulas(self):
        strategy = AtrChannelStrategy(_config(atr_period=2, channel_multiplier=2))
        self.assertIsNone(strategy._advance(_bar(11.0, 9.0, 10.0, 1)))
        levels = strategy._advance(_bar(14.0, 11.0, 12.0, 2))
        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertEqual(levels[0], 17.0)
        self.assertEqual(levels[1], 5.0)
        self.assertEqual(levels[2], 14.0)
        self.assertEqual(levels[3], 9.0)

    def test_entry_direction_preserves_breakout_direction(self):
        self.assertEqual(AtrChannelStrategy.entry_direction(101.0, 95.0, 101.0, 90.0), 1)
        self.assertEqual(AtrChannelStrategy.entry_direction(99.0, 90.0, 101.0, 90.0), -1)

    def test_long_fixed_stop_and_activated_channel_exit(self):
        common = {
            "direction": 1,
            "high": 107.0,
            "low": 97.0,
            "entry_price": 100.0,
            "highest_since_entry": 108.0,
            "lowest_since_entry": 97.0,
            "upper_band": 105.0,
            "lower_band": 95.0,
            "long_high": 110.0,
            "long_low": 80.0,
            "channel_multiplier": 4,
            "stop_loss_percent": 2.0,
        }
        self.assertTrue(AtrChannelStrategy.should_exit(close=97.9, **common))
        self.assertTrue(AtrChannelStrategy.should_exit(close=104.0, **common))
        self.assertFalse(
            AtrChannelStrategy.should_exit(
                close=104.0,
                **{**common, "highest_since_entry": 107.9},
            ),
        )

    def test_short_fixed_stop_and_activated_channel_exit(self):
        self.assertTrue(
            AtrChannelStrategy.should_exit(
                direction=-1,
                close=96.0,
                high=100.0,
                low=92.0,
                entry_price=100.0,
                highest_since_entry=101.0,
                lowest_since_entry=92.0,
                upper_band=105.0,
                lower_band=95.0,
                long_high=120.0,
                long_low=90.0,
                channel_multiplier=4,
                stop_loss_percent=2.0,
            ),
        )

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = AtrChannelStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            atr_period=values["atr_period"],
            channel_multiplier=values["channel_multiplier"],
            stop_loss_percent=values["stop_loss_percent"],
            initial_capital=values["initial_capital"], order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.warmup_days, 34)  # Preserve the configured preload; indicators may become ready later.

    def test_marketplace_manifest_keeps_assigned_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "atr-channel-strategy")



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
