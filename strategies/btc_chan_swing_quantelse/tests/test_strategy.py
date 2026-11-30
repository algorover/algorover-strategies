import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.btc_chan_swing_quantelse import BtcChanSwingQuantelse, BtcChanSwingQuantelseConfig
from strategies.btc_chan_swing_quantelse.strategy import PriceBar, analyze_chan, normalize_inclusions


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        strategy = BtcChanSwingQuantelse(BtcChanSwingQuantelseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        ))
        self.assertEqual(strategy.config.window, 120)

    def test_inclusion_normalization(self):
        bars = [
            PriceBar(0, 0, 10, 12, 8, 11, 1),
            PriceBar(1, 1, 11, 11.5, 9, 10, 1),
        ]
        normalized = normalize_inclusions(bars)
        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized[0].volume, 2)

    def test_chan_analysis_is_bounded(self):
        bars = [PriceBar(i, i, 100 + i % 3, 102 + (i % 7), 98 - (i % 5), 100 + (i % 11), 1) for i in range(120)]
        result = analyze_chan(bars, 0.015)
        self.assertIn(result.direction, {-1, 0, 1})
        self.assertGreaterEqual(result.normalized_bars, 1)

    def test_managed_sizing_counts_current_and_reserved_exposure(self):
        strategy = BtcChanSwingQuantelse(
            BtcChanSwingQuantelseConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.6,
                max_equivalent_leverage=1.0,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.btc_chan_swing_quantelse.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertAlmostEqual(quantity.as_double(), 1.5)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")

        for snapshot in ((100.0, 100.0, 0.0), (100.0, 0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.btc_chan_swing_quantelse.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")

    def test_loss_stop_uses_actual_average_entry(self):
        strategy = BtcChanSwingQuantelse(
            BtcChanSwingQuantelseConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0,
                order_fraction=0.3,
            )
        )
        with patch.object(strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(strategy._loss_exit_hit(87.0, is_long=True, is_short=False))
            self.assertFalse(strategy._loss_exit_hit(89.0, is_long=True, is_short=False))


if __name__ == "__main__":
    unittest.main()
