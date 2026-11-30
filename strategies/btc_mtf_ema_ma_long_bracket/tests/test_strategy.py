import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.btc_mtf_ema_ma_long_bracket import BtcMtfEmaMaLongBracket, BtcMtfEmaMaLongBracketConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.day_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = BtcMtfEmaMaLongBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.day_type,
            ma50_length=5,
            ma200_length=10,
            ema_length=5,
            warmup_days=30,
            initial_capital=100000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        self.strategy = BtcMtfEmaMaLongBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.ema_length, 5)

    def test_entry_uses_managed_equity_and_exposure_snapshot(self) -> None:
        strategy = self.strategy
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.btc_mtf_ema_ma_long_bracket.strategy.sizing_snapshot",
                return_value=(100000.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(50000.0)
        self.assertAlmostEqual(quantity.as_double(), 0.6)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")

        with patch(
            "strategies.btc_mtf_ema_ma_long_bracket.strategy.sizing_snapshot",
            return_value=(100000.0, 100000.0, 0.0),
        ):
            self.assertIsNone(strategy._qty(50000.0))

    def test_bracket_exit_is_reduce_only(self) -> None:
        source = __import__(
            "inspect"
        ).getsource(BtcMtfEmaMaLongBracket.on_bar)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(15):
            close += 200.0
            self.strategy._advance_htf(close)
        for index in range(15, 25):
            close += 150.0
            start_long, close_when = self.strategy._advance_ltf(
                _bar(self.day_type, close, index),
                trade=False,
            )
            self.assertFalse(start_long)
            self.assertFalse(close_when)
        start_long, close_when = self.strategy._advance_ltf(
            _bar(self.day_type, close, 25),
            trade=True,
        )
        self.assertIsInstance(start_long, bool)
        self.assertIsInstance(close_when, bool)


if __name__ == "__main__":
    unittest.main()
