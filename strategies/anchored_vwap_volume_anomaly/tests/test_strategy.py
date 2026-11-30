from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.anchored_vwap_volume_anomaly.strategy import AnchoredVwapState
from strategies.anchored_vwap_volume_anomaly.strategy import AnchoredVwapVolumeAnomalyStrategy
from strategies.anchored_vwap_volume_anomaly.strategy import AnchoredVwapVolumeAnomalyStrategyConfig
from strategies.anchored_vwap_volume_anomaly.strategy import VwapLevels
from strategies.anchored_vwap_volume_anomaly.strategy import WilderRsi
from strategies.anchored_vwap_volume_anomaly.strategy import decide_actions
from strategies.anchored_vwap_volume_anomaly.strategy import entry_signals


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def source_default_config() -> AnchoredVwapVolumeAnomalyStrategyConfig:
    """Construct the representable numeric FMZ defaults explicitly."""
    return AnchoredVwapVolumeAnomalyStrategyConfig(
        instrument_id=INSTRUMENT,
        bar_type=BAR_TYPE,
        volume_sma_period=20,
        volume_threshold=2.0,
        displacement_percentage=0.01,
        rsi_period=14,
        long_exit_rsi=70.0,
        short_exit_rsi=30.0,
        order_fraction=0.10,
    )


class AnchoredVwapVolumeAnomalyStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = AnchoredVwapVolumeAnomalyStrategy(source_default_config())
        self.assertEqual(strategy.config.volume_sma_period, 20)
        self.assertEqual(strategy.config.volume_threshold, 2.0)
        self.assertEqual(strategy.config.displacement_percentage, 0.01)
        self.assertEqual(strategy.config.rsi_period, 14)
        self.assertEqual(strategy.config.long_exit_rsi, 70.0)
        self.assertEqual(strategy.config.short_exit_rsi, 30.0)

    def test_year_extreme_anchors_reset_after_current_bar_is_included(self) -> None:
        state = AnchoredVwapState(volume_sma_period=3, volume_threshold=2.0)
        first = state.update(year=2025, high=10.0, low=5.0, close=8.0, volume=1.0)
        second = state.update(year=2025, high=9.0, low=6.0, close=6.0, volume=1.0)
        new_high = state.update(year=2025, high=11.0, low=7.0, close=10.0, volume=1.0)
        self.assertEqual(first.year_high_anchor, 8.0)
        self.assertEqual(second.year_high_anchor, 7.0)
        self.assertEqual(new_high.year_high_anchor, 10.0)
        self.assertAlmostEqual(new_high.year_low_anchor, 8.0)

    def test_abnormal_volume_anchor_waits_for_full_sma_and_new_record(self) -> None:
        state = AnchoredVwapState(volume_sma_period=3, volume_threshold=1.5)
        state.update(year=2025, high=3.0, low=1.0, close=2.0, volume=1.0)
        state.update(year=2025, high=3.0, low=1.0, close=4.0, volume=1.0)
        anchor = state.update(year=2025, high=3.0, low=1.0, close=9.0, volume=7.0)
        after = state.update(year=2025, high=3.0, low=1.0, close=3.0, volume=1.0)
        self.assertTrue(anchor.new_high_volume_anchor)
        self.assertEqual(anchor.high_volume_anchor, 9.0)
        self.assertFalse(after.new_high_volume_anchor)
        self.assertEqual(after.high_volume_anchor, 8.25)

    def test_entry_signals_preserve_level_order_and_source_gap_expression(self) -> None:
        levels = VwapLevels(100.0, 110.0, 90.0, 105.0, False)
        signals = entry_signals(
            previous_close=99.0,
            open_price=99.0,
            high=112.0,
            low=89.0,
            close=106.0,
            levels=levels,
        )
        self.assertEqual(signals, ("long", "short", "long", "long"))
        source_gap_signals = entry_signals(
            previous_close=101.0,
            open_price=99.0,
            high=102.0,
            low=98.0,
            close=101.0,
            levels=VwapLevels(100.0, 200.0, 50.0, 300.0, False),
        )
        # The source conjunction cannot be true for these ordered prices, so it
        # does not suppress the otherwise valid touch signal.
        self.assertEqual(source_gap_signals, ("long",))

    def test_rsi_exit_and_reversal_follow_net_position_lifecycle(self) -> None:
        self.assertEqual(
            decide_actions(
                signals=("short",),
                rsi=75.0,
                long_exit_rsi=70.0,
                short_exit_rsi=30.0,
                is_long=True,
                is_short=False,
            ),
            ("exit",),
        )
        self.assertEqual(
            decide_actions(
                signals=("long",),
                rsi=50.0,
                long_exit_rsi=70.0,
                short_exit_rsi=30.0,
                is_long=False,
                is_short=True,
            ),
            ("exit", "enter_long"),
        )

    def test_wilder_rsi_initializes_after_source_period_deltas(self) -> None:
        rsi = WilderRsi(period=3)
        outputs = [rsi.update(value) for value in (1.0, 2.0, 3.0, 2.0, 4.0)]
        self.assertEqual(outputs[:3], [None, None, None])
        self.assertAlmostEqual(outputs[3], 66.6666666667)
        self.assertAlmostEqual(outputs[4], 83.3333333333)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        values = payload["strategy"]
        config = AnchoredVwapVolumeAnomalyStrategyConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        AnchoredVwapVolumeAnomalyStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertLess(config.short_exit_rsi, config.long_exit_rsi)
        self.assertGreaterEqual(config.warmup_days * 6, config.volume_sma_period)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_discovery_resolves_exact_exported_classes(self) -> None:
        descriptor = resolve_strategy("anchored_vwap_volume_anomaly", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.config_cls, AnchoredVwapVolumeAnomalyStrategyConfig)
        self.assertIs(descriptor.strategy_cls, AnchoredVwapVolumeAnomalyStrategy)


if __name__ == "__main__":
    unittest.main()
