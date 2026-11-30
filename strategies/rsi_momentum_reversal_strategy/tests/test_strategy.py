import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_momentum_reversal_strategy import (
    RsiMomentumReversalStrategy,
    RsiMomentumReversalStrategyConfig,
)
from strategies.rsi_momentum_reversal_strategy.strategy import _select_entry


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = RsiMomentumReversalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            rsi_limit=25.0,
            notional_fraction=1.0,
            allow_long=True,
            allow_short=True,
            use_martingale=False,
            use_crsi=True,
            use_fast_rsi=True,
            combined_mode=True,
            use_body_filter=True,
            use_color_filter=True,
        )
        strategy = RsiMomentumReversalStrategy(config)
        self.assertEqual(strategy.config.rsi_limit, 25.0)
        self.assertEqual(strategy.config.notional_fraction, 1.0)

    def test_source_signal_direction_and_combined_mode(self):
        common = {
            "limit": 25.0,
            "body_ok": True,
            "position_side": 0,
            "close": 90.0,
            "average_entry": None,
            "use_crsi": True,
            "use_fast_rsi": True,
            "combined_mode": True,
            "allow_long": True,
            "allow_short": True,
        }
        self.assertEqual(
            _select_entry(crsi=20.0, fast_rsi=20.0, bar_color=-1, **common),
            1,
        )
        self.assertEqual(
            _select_entry(crsi=80.0, fast_rsi=80.0, bar_color=1, **common),
            -1,
        )
        self.assertEqual(
            _select_entry(crsi=20.0, fast_rsi=30.0, bar_color=-1, **common),
            0,
        )

    def test_pyramiding_requires_a_worse_price(self):
        common = {
            "crsi": 20.0,
            "fast_rsi": 20.0,
            "limit": 25.0,
            "bar_color": -1,
            "body_ok": True,
            "position_side": 1,
            "average_entry": 100.0,
            "use_crsi": True,
            "use_fast_rsi": True,
            "combined_mode": True,
            "allow_long": True,
            "allow_short": True,
        }
        self.assertEqual(_select_entry(close=99.0, **common), 1)
        self.assertEqual(_select_entry(close=101.0, **common), 0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = RsiMomentumReversalStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("rsi_momentum_reversal_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, RsiMomentumReversalStrategy)
        self.assertIs(descriptor.config_cls, RsiMomentumReversalStrategyConfig)


if __name__ == "__main__":
    unittest.main()
