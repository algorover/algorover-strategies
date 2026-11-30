import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.consecutive_up_down_reverse_sl_tp import ConsecutiveUpDownReverseSlTp
from strategies.consecutive_up_down_reverse_sl_tp import ConsecutiveUpDownReverseSlTpConfig
from strategies.consecutive_up_down_reverse_sl_tp.strategy import _PineAtr
from strategies.consecutive_up_down_reverse_sl_tp.strategy import _directed_signals
from strategies.consecutive_up_down_reverse_sl_tp.strategy import _next_counts


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = ConsecutiveUpDownReverseSlTpConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            direction=0,
            consecutive_bars_up=3,
            consecutive_bars_down=4,
            use_stop_loss_take_profit=True,
            stop_type="ATR Stop",
            swing_lookback=10,
            swing_increment_pct=2.0,
            atr_length=14,
            atr_multiple=5.0,
            take_profit_rrr=5.0,
            trailing_stop=True,
            allow_direct_reverse=True,
            reverse_trades=False,
            order_fraction=1.0,
            warmup_days=42,
        )
        strategy = ConsecutiveUpDownReverseSlTp(config)
        self.assertEqual(strategy.config.stop_type, "ATR Stop")

    def test_consecutive_counts_and_reverse_mapping(self):
        previous = 100.0
        ups = downs = 0
        for close in (101.0, 102.0, 103.0):
            ups, downs = _next_counts(previous, close, ups, downs)
            previous = close
        self.assertEqual((ups, downs), (3, 0))
        self.assertEqual(
            _directed_signals(True, False, reverse_trades=False, direction=0),
            (True, False),
        )
        self.assertEqual(
            _directed_signals(True, False, reverse_trades=True, direction=0),
            (False, True),
        )

    def test_pine_atr_uses_sma_seed_then_rma(self):
        atr = _PineAtr(3)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(atr.update(13.0, 10.0, 12.0))
        self.assertAlmostEqual(atr.update(15.0, 11.0, 14.0), 3.0)
        self.assertAlmostEqual(atr.update(16.0, 13.0, 15.0), 3.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = ConsecutiveUpDownReverseSlTpConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])

    def test_local_discovery(self):
        descriptor = resolve_strategy("consecutive_up_down_reverse_sl_tp", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, ConsecutiveUpDownReverseSlTp)
        self.assertIs(descriptor.config_cls, ConsecutiveUpDownReverseSlTpConfig)


if __name__ == "__main__":
    unittest.main()
