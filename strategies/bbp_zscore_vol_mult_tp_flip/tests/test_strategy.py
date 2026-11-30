import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bbp_zscore_vol_mult_tp_flip import BbpZscoreVolMultTpFlip, BbpZscoreVolMultTpFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")



def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = int(datetime(2024, 6, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BbpZscoreVolMultTpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        self.assertEqual(BbpZscoreVolMultTpFlip(config).config.order_fraction, 0.30)

    def test_advance_smoke(self):
        strategy = BbpZscoreVolMultTpFlip(
            BbpZscoreVolMultTpFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100000.0,
                order_fraction=0.3,
            ),
        )
        n = 300 if "bbp_zscore_vol_mult_tp_flip" == "bbp_zscore_vol_mult_tp_flip" else 90
        for i in range(n):
            strategy._advance(_bar(BAR_TYPE, 50000.0 + i, i), trade=False)

    def _managed_strategy(self):
        strategy = BbpZscoreVolMultTpFlip(
            BbpZscoreVolMultTpFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.3,
                max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def _assert_exposure_rejection(self, output):
        line = output.getvalue().strip()
        self.assertTrue(line.startswith("EDGE_EVENT "))
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_opening_rejects_existing_position_and_reserved_order(self):
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bbp_zscore_vol_mult_tp_flip.strategy.sizing_snapshot",
                    return_value=(100.0, gross, reserved),
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(self._managed_strategy()._qty(10.0))
            self._assert_exposure_rejection(output)

    def test_flat_opening_uses_contract_units_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bbp_zscore_vol_mult_tp_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["actual_notional"], 30.0)


if __name__ == "__main__":
    unittest.main()
