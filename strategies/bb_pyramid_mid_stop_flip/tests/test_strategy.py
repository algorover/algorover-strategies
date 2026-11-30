import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_pyramid_mid_stop_flip import BbPyramidMidStopFlip, BbPyramidMidStopFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 86_400_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=Price.from_str(f"{close + 25:.2f}"),
        low=Price.from_str(f"{close - 25:.2f}"),
        close=price,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BAR_TYPE,
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.2,
            "max_equivalent_leverage": 1.2,
        }
        values.update(overrides)
        return BbPyramidMidStopFlipConfig(**values)

    def test_config_constructs(self):
        config = self._config()
        strategy = BbPyramidMidStopFlip(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.max_legs, 4)
        self.assertEqual(strategy.config.order_fraction, 0.3)

    def test_advance_synthetic_bars(self):
        config = self._config()
        strategy = BbPyramidMidStopFlip(config)
        last = None
        for i in range(30):
            last = strategy._advance(_bar(50000.0 + (i % 9) * 80.0, i), trade=False)
        self.assertIsNotNone(last)
        self.assertEqual(len(last), 8)
        result = strategy._advance(_bar(50100.0, 30), trade=True)
        self.assertEqual(len(result), 8)

    def _managed_strategy(self, *, snapshot=(100.0, 0.0, 0.0)):
        strategy = BbPyramidMidStopFlip(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy, snapshot

    def test_managed_sizing_uses_contract_multiplier_and_emits_approval(self):
        strategy, snapshot = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_pyramid_mid_stop_flip.strategy.sizing_snapshot",
                return_value=snapshot,
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_pyramid_exposure_envelope_rejects_next_leg(self):
        strategy, _ = self._managed_strategy(snapshot=(100.0, 100.0, 0.0))
        output = StringIO()
        with (
            patch(
                "strategies.bb_pyramid_mid_stop_flip.strategy.sizing_snapshot",
                return_value=(100.0, 100.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(
            payload["error"]["code"], "order_sizing_exposure_limit_exceeded"
        )

    def test_reserved_opening_exposure_is_counted_for_pyramid(self):
        strategy, _ = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_pyramid_mid_stop_flip.strategy.sizing_snapshot",
                return_value=(100.0, 60.0, 60.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(
            payload["error"]["code"], "order_sizing_exposure_limit_exceeded"
        )

    def test_package_discovery_and_bracket_exit(self):
        resolved = resolve_strategy(
            "bb_pyramid_mid_stop_flip",
            strategies_root=__import__("pathlib").Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbPyramidMidStopFlip)
        strategy = BbPyramidMidStopFlip(self._config())
        strategy._saved_ph = 110.0
        strategy._avg_px = lambda: 100.0
        self.assertTrue(
            strategy._exit_hit(
                is_long=True,
                mid_cross=False,
                high=100.0,
                low=89.0,
                middle=100.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
