import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_confirmation_donchian_channel_trend.strategy import (
    DualConfirmationDonchianChannelTrend,
)
from strategies.dual_confirmation_donchian_channel_trend.strategy import (
    DualConfirmationDonchianChannelTrendConfig,
)


def _strategy(**overrides) -> DualConfirmationDonchianChannelTrend:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        "length": 2,
    }
    values.update(overrides)
    return DualConfirmationDonchianChannelTrend(
        DualConfirmationDonchianChannelTrendConfig(**values),
    )


class DualConfirmationDonchianChannelTrendTest(unittest.TestCase):
    def test_explicit_config_matches_fmz_defaults(self) -> None:
        config = DualConfirmationDonchianChannelTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.length, 20)
        self.assertTrue(config.wait_for_confirmation)
        self.assertTrue(config.include_shorts)

    def test_two_consecutive_upper_advances_confirm_long(self) -> None:
        strategy = _strategy()

        self.assertEqual(strategy._update_signal(10.0, 5.0), (False, False))
        self.assertEqual(strategy._update_signal(11.0, 6.0), (False, False))
        self.assertEqual(strategy._update_signal(12.0, 7.0), (False, False))
        self.assertEqual(strategy._update_signal(13.0, 8.0), (True, False))

    def test_two_consecutive_lower_advances_confirm_short(self) -> None:
        strategy = _strategy()

        self.assertEqual(strategy._update_signal(10.0, 5.0), (False, False))
        self.assertEqual(strategy._update_signal(9.0, 4.0), (False, False))
        self.assertEqual(strategy._update_signal(8.0, 3.0), (False, False))
        self.assertEqual(strategy._update_signal(7.0, 2.0), (False, True))

    def test_upper_advance_has_source_precedence(self) -> None:
        strategy = _strategy(wait_for_confirmation=False)
        strategy._update_signal(10.0, 5.0)
        strategy._update_signal(11.0, 4.0)

        self.assertEqual(strategy._update_signal(12.0, 3.0), (True, False))

    def test_confirmation_can_be_disabled(self) -> None:
        strategy = _strategy(wait_for_confirmation=False)
        strategy._update_signal(10.0, 5.0)
        strategy._update_signal(10.0, 5.0)

        self.assertEqual(strategy._update_signal(11.0, 6.0), (True, False))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DualConfirmationDonchianChannelTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            length=strategy_values["length"],
            wait_for_confirmation=strategy_values["wait_for_confirmation"],
            include_shorts=strategy_values["include_shorts"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.length + 2)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "dual_confirmation_donchian_channel_trend", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DualConfirmationDonchianChannelTrend)
        self.assertIs(descriptor.config_cls, DualConfirmationDonchianChannelTrendConfig)


if __name__ == "__main__":
    unittest.main()
