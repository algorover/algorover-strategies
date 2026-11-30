import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from strategies.bollinger_momentum import BollingerMomentum
from strategies.bollinger_momentum import BollingerMomentumConfig


class BollingerMomentumTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BollingerMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.2,
            max_total_exposure_fraction=0.95,
            max_equivalent_leverage=1.0,
        )
        self.strategy = BollingerMomentum(self.config)
        self.strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )

    def test_package_exports_one_config_and_strategy(self) -> None:
        import strategies.bollinger_momentum as package

        exported = [getattr(package, name) for name in package.__all__]
        self.assertEqual(
            [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)],
            [BollingerMomentumConfig],
        )
        self.assertEqual(
            [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)],
            [BollingerMomentum],
        )

    def test_managed_sizing_uses_current_equity_and_emits_approval(self) -> None:
        output = StringIO()
        with (
            patch(
                "strategies.bollinger_momentum.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = self.strategy._position_quantity(10.0)

        self.assertEqual(quantity.as_double(), 1.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 20.0)

    def test_filled_or_reserved_opening_exposure_is_rejected(self) -> None:
        for snapshot in ((100.0, 90.0, 0.0), (100.0, 0.0, 90.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bollinger_momentum.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(self.strategy._position_quantity(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
            self.assertEqual(payload["event"], "order_sizing.rejected")
            self.assertEqual(
                payload["error"]["code"], "order_sizing_exposure_limit_exceeded"
            )
            self.assertEqual(payload["error"]["effect"], "known_no_effect")
            self.assertFalse(payload["error"]["retry_safe"])
            self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_average_fill_loss_stop_is_an_exit_guard(self) -> None:
        with patch.object(self.strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(self.strategy._loss_exit_hit(87.0, is_long=True))
            self.assertFalse(self.strategy._loss_exit_hit(89.0, is_long=True))
            self.assertTrue(self.strategy._loss_exit_hit(113.0, is_long=False))
            self.assertFalse(self.strategy._loss_exit_hit(111.0, is_long=False))

    def test_preset_has_v3_runtime_fields(self) -> None:
        preset = json.loads(
            (Path(__file__).parents[1] / "configs" / "default.json").read_text()
        )
        strategy = preset["strategy"]
        self.assertEqual(strategy["order_fraction"], 0.95)
        self.assertEqual(strategy["max_total_exposure_fraction"], 0.95)
        self.assertEqual(strategy["max_equivalent_leverage"], 10.0)
        self.assertNotIn("notional_fraction", strategy)


if __name__ == "__main__":
    unittest.main()
