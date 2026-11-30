import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.darvas_box_ma_breakout import (
    DarvasBoxMaBreakout,
    DarvasBoxMaBreakoutConfig,
)


class DarvasBoxMaBreakoutTests(unittest.TestCase):
    def _strategy(self, **overrides) -> DarvasBoxMaBreakout:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            "ma_period": 3,
        }
        values.update(overrides)
        return DarvasBoxMaBreakout(DarvasBoxMaBreakoutConfig(**values))

    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = DarvasBoxMaBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            box_length=5,
            ma_period=25,
        )
        strategy = DarvasBoxMaBreakout(config)
        self.assertEqual(strategy.config.box_length, 5)
        self.assertEqual(strategy.config.ma_period, 25)

    def test_box_breakout_and_bottom_exit_signals(self) -> None:
        strategy = self._strategy()
        bars = [
            (10.0, 8.0, 9.0),
            (12.0, 9.0, 11.0),
            (11.0, 9.0, 10.0),
            (10.5, 8.5, 10.0),
            (10.0, 8.0, 9.5),
        ]
        for high, low, close in bars:
            self.assertEqual(
                strategy._advance_values(high=high, low=low, close=close),
                (False, False),
            )

        self.assertEqual(strategy._top_box, 12.0)
        self.assertEqual(strategy._bottom_box, 8.0)
        self.assertEqual(
            strategy._advance_values(high=12.5, low=9.0, close=12.5),
            (True, False),
        )
        self.assertEqual(
            strategy._advance_values(high=9.0, low=7.0, close=7.5),
            (False, True),
        )

    def test_breakout_requires_close_above_moving_average(self) -> None:
        strategy = self._strategy(ma_period=2)
        strategy._top_box = 10.0
        strategy._bottom_box = 5.0
        strategy._previous_close = 9.0
        strategy._ma.update_raw(20.0)
        self.assertEqual(
            strategy._advance_values(high=11.0, low=9.0, close=11.0),
            (False, False),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DarvasBoxMaBreakoutConfig(**strategy_values)
        self.assertEqual(config.instrument_id, payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(config.bar_type, payload["backtest"]["markets"][0]["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.ma_period)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy("darvas_box_ma_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, DarvasBoxMaBreakoutConfig)
        self.assertIs(descriptor.strategy_cls, DarvasBoxMaBreakout)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_bottom_exit_latches_despite_pending():
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_long=lambda _:True),_exit_pending=False,
        _advance=Mock(return_value=(False,True)),_has_pending=lambda:True,
        cancel_all_orders=Mock(),close_all_positions=Mock())
    bar=SimpleNamespace(bar_type='bar')
    DarvasBoxMaBreakout.on_bar(strategy,bar)
    assert strategy._exit_pending
    strategy._advance.return_value=(False,False)
    DarvasBoxMaBreakout.on_bar(strategy,bar)
    assert strategy.close_all_positions.call_count==2
    strategy.close_all_positions.assert_called_with('id',reduce_only=True)
