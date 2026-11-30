import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.bbma_breakthrough_strategy.strategy import BBMABreakthroughStrategy
from strategies.bbma_breakthrough_strategy.strategy import BBMABreakthroughStrategyConfig
from strategies.bbma_breakthrough_strategy.strategy import _BBMASignalState


class BBMABreakthroughStrategyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
        )

    def test_default_config_preserves_source_parameters(self) -> None:
        config = BBMABreakthroughStrategyConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.95,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )

        self.assertEqual(config.bbma_length, 20)
        self.assertEqual(config.deviation, 2.0)
        self.assertEqual(config.ema_period, 50)
        self.assertEqual(config.fast_ema_period, 10)
        self.assertEqual(config.stop_loss_percentage, 1.0)
        self.assertEqual(config.take_profit_percentage, 2.0)

    def test_simultaneous_upper_and_fast_ema_cross_produces_long(self) -> None:
        state = _BBMASignalState(3, 1.0, 5, 3)
        for close in (10.0, 10.0, 10.0):
            self.assertFalse(state.update(close).long)

        signal = state.update(13.0)

        self.assertTrue(signal.long)
        self.assertFalse(signal.short)

    def test_simultaneous_lower_and_fast_ema_cross_produces_short(self) -> None:
        state = _BBMASignalState(3, 1.0, 5, 3)
        for close in (10.0, 10.0, 10.0):
            self.assertFalse(state.update(close).short)

        signal = state.update(7.0)

        self.assertFalse(signal.long)
        self.assertTrue(signal.short)

    def test_band_cross_without_fast_ema_cross_is_rejected(self) -> None:
        state = _BBMASignalState(3, 0.5, 5, 2)
        for close in (8.0, 9.0, 10.0):
            state.update(close)

        signal = state.update(10.5)

        self.assertFalse(signal.long)
        self.assertFalse(signal.short)

    def test_exit_prices_put_the_stop_on_the_losing_side(self) -> None:
        config = BBMABreakthroughStrategyConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.95,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BBMABreakthroughStrategy(config)

        self.assertEqual(strategy._exit_prices(OrderSide.BUY, 100.0), (99.0, 102.0))
        self.assertEqual(strategy._exit_prices(OrderSide.SELL, 100.0), (101.0, 98.0))

    def _managed_strategy(self):
        strategy = BBMABreakthroughStrategy(
            BBMABreakthroughStrategyConfig(
                instrument_id=self.instrument_id,
                bar_type=self.bar_type,
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        return strategy

    def test_managed_sizing_uses_exposure_and_emits_approval(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bbma_breakthrough_strategy.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)

    def test_exposure_and_precision_rejections_use_shared_codes(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bbma_breakthrough_strategy.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bbma_breakthrough_strategy.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_strategy_resolves_and_manifest_is_versioned(self) -> None:
        resolved = resolve_strategy(
            "bbma_breakthrough_strategy",
            strategies_root=Path(__file__).parents[1],
        )
        self.assertEqual(resolved.strategy_cls, BBMABreakthroughStrategy)
        marketplace = json.loads(
            (Path(__file__).parent / "marketplace.json").read_text(encoding="utf-8")
        )
        self.assertEqual(marketplace["version"], "2.0.5")


if __name__ == "__main__":
    unittest.main()
