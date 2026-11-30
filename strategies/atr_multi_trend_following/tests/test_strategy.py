import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.atr_multi_trend_following import AtrMultiTrendFollowing
from strategies.atr_multi_trend_following import AtrMultiTrendFollowingConfig
from strategies.atr_multi_trend_following.strategy import _PineAtr, _TrendSignal


class AtrMultiTrendFollowingTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = AtrMultiTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )

        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.atr_multiplier, 3.0)
        self.assertTrue(config.change_atr)
        self.assertEqual(config.take_profit_percent, 5.0)
        self.assertEqual(config.stop_loss_percent, 2.0)
        self.assertEqual((config.from_year, config.from_month, config.from_day), (2018, 9, 1))
        self.assertEqual((config.to_year, config.to_month, config.to_day), (9999, 1, 1))

    def test_signal_is_long_only_on_bearish_to_bullish_flip(self):
        state = _TrendSignal(atr_period=1, atr_multiplier=1.0, change_atr=True)

        outputs = [
            state.update(11.0, 9.0, 10.0),
            state.update(10.0, 8.0, 9.0),
            state.update(7.0, 5.0, 6.0),
            state.update(12.0, 10.0, 11.0),
        ]

        self.assertEqual(outputs[2], (False, -1))
        self.assertEqual(outputs[3], (True, 1))
        self.assertEqual(sum(signal for signal, _ in outputs), 1)

    def test_atr_modes_preserve_source_initialization(self):
        wilder = _PineAtr(period=2, use_wilder=True)
        simple = _PineAtr(period=2, use_wilder=False)

        self.assertIsNone(wilder.update(11.0, 9.0, 10.0))
        self.assertIsNone(simple.update(11.0, 9.0, 10.0))
        self.assertEqual(wilder.update(13.0, 10.0, 12.0), 2.5)
        self.assertIsNone(simple.update(13.0, 10.0, 12.0))
        self.assertEqual(simple.update(12.0, 8.0, 9.0), 3.5)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        config = AtrMultiTrendFollowingConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.atr_period)
        self.assertLessEqual(
            (config.from_year, config.from_month, config.from_day),
            (config.to_year, config.to_month, config.to_day),
        )

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy("atr_multi_trend_following", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.config_cls, AtrMultiTrendFollowingConfig)
        self.assertIs(descriptor.strategy_cls, AtrMultiTrendFollowing)


class ExposureRejectTests(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000.0,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )


if __name__ == "__main__":
    unittest.main()
