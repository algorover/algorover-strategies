import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.btc_ema_trend_quantelse import BtcEmaTrendQuantelse, BtcEmaTrendQuantelseConfig
from strategies.btc_ema_trend_quantelse.strategy import bracket_hit, volume_confirmation


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        strategy = BtcEmaTrendQuantelse(BtcEmaTrendQuantelseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        ))
        self.assertEqual(strategy.config.fast_period, 24)

    def test_volume_confirmation(self):
        self.assertEqual(volume_confirmation(120, 100, 1, 1.1), 1)
        self.assertEqual(volume_confirmation(120, 100, -1, 1.1), -1)
        self.assertEqual(volume_confirmation(105, 100, 1, 1.1), 0)

    def test_long_bracket(self):
        self.assertTrue(bracket_hit(long=True, high=104, low=99, stop=98, take_profit=104, trailing=99.5))

    def test_managed_sizing_counts_current_and_reserved_exposure(self):
        strategy = BtcEmaTrendQuantelse(
            BtcEmaTrendQuantelseConfig(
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
                "strategies.btc_ema_trend_quantelse.strategy.sizing_snapshot",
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
                    "strategies.btc_ema_trend_quantelse.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")


if __name__ == "__main__":
    unittest.main()
