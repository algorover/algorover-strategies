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

from algorover_backtest_core.discovery import resolve_strategy
from strategies.bb_percent_b_strategy import BbPercentBStrategy
from strategies.bb_percent_b_strategy import BbPercentBStrategyConfig


class BbPercentBStrategyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BbPercentBStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.2,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        self.strategy = BbPercentBStrategy(self.config)

    def test_defaults_match_fmz_source(self) -> None:
        self.assertEqual(self.config.length, 21)
        self.assertEqual(self.config.stddev_multiplier, 2.0)
        self.assertEqual(self.config.overbought, 1.2)
        self.assertEqual(self.config.overbought_close, 1.0)
        self.assertEqual(self.config.oversold, -0.2)
        self.assertEqual(self.config.oversold_close, 0.2)
        self.assertEqual(self.config.order_fraction, 0.2)
        self.assertEqual(self.config.stop_loss_pct, 8.0)

    def test_flat_entries_preserve_signal_direction_and_strict_boundaries(self) -> None:
        self.assertEqual(self.strategy._signal_for_state(-0.21, is_long=False, is_short=False), "enter_long")
        self.assertEqual(self.strategy._signal_for_state(1.21, is_long=False, is_short=False), "enter_short")
        self.assertEqual(self.strategy._signal_for_state(-0.2, is_long=False, is_short=False), "hold")
        self.assertEqual(self.strategy._signal_for_state(1.2, is_long=False, is_short=False), "hold")

    def test_position_exits_preserve_inclusive_boundaries(self) -> None:
        self.assertEqual(self.strategy._signal_for_state(0.2, is_long=True, is_short=False), "exit")
        self.assertEqual(self.strategy._signal_for_state(0.19, is_long=True, is_short=False), "hold")
        self.assertEqual(self.strategy._signal_for_state(1.0, is_long=False, is_short=True), "exit")
        self.assertEqual(self.strategy._signal_for_state(1.01, is_long=False, is_short=True), "hold")

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.bb_percent_b_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [BbPercentBStrategyConfig])
        self.assertEqual(strategies, [BbPercentBStrategy])

    def test_managed_sizing_counts_exposure_and_emits_approval(self) -> None:
        self.strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_strategy.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = self.strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 1.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 20.0)
        self.assertEqual(payload["context"]["actual_notional"], 20.0)

    def test_existing_filled_or_reserved_exposure_is_rejected(self) -> None:
        self.strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        for snapshot in ((100.0, 90.0, 0.0), (100.0, 0.0, 90.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bb_percent_b_strategy.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(self.strategy._position_quantity(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["event"], "order_sizing.rejected")
            self.assertEqual(
                payload["error"]["code"], "order_sizing_exposure_limit_exceeded"
            )

    def test_leverage_scales_managed_target_notional(self) -> None:
        config = BbPercentBStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=2.0,
            order_fraction=0.2,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
        )
        strategy = BbPercentBStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_strategy.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 4.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["context"]["target_notional"], 40.0)

    def test_minimum_quantity_rejection_uses_shared_code(self) -> None:
        self.strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=Quantity.from_str("2.001"),
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_strategy.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(self.strategy._position_quantity(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_size_below_minimum")

    def test_precision_failure_uses_order_quantity_invalid(self) -> None:
        self.strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: (_ for _ in ()).throw(
                ValueError("precision rejected")
            ),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_strategy.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(self.strategy._position_quantity(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_loss_exit_uses_average_fill_direction(self) -> None:
        self.assertTrue(
            self.strategy._loss_exit_hit(
                91.9, entry_price=100.0, is_long=True, is_short=False
            )
        )
        self.assertTrue(
            self.strategy._loss_exit_hit(
                108.1, entry_price=100.0, is_long=False, is_short=True
            )
        )
        self.assertFalse(
            self.strategy._loss_exit_hit(
                95.0, entry_price=100.0, is_long=False, is_short=False
            )
        )

    def test_discovery_and_marketplace_version(self) -> None:
        resolved = resolve_strategy(
            "bb_percent_b_strategy",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbPercentBStrategy)
        self.assertEqual(resolved.config_cls, BbPercentBStrategyConfig)


if __name__ == "__main__":
    unittest.main()
