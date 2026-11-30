import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bi_directional_trend_tracking_ma_crossover import (
    BiDirectionalTrendTrackingMaCrossover,
    BiDirectionalTrendTrackingMaCrossoverConfig,
)
from strategies.bi_directional_trend_tracking_ma_crossover.strategy import (
    _SignalEngine,
)


class BiDirectionalTrendTrackingMaCrossoverTests(unittest.TestCase):
    def _config(self, **overrides) -> BiDirectionalTrendTrackingMaCrossoverConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            "initial_capital": 100000.0,
            "leverage": 1.0,
            "order_fraction": 0.03,
            "max_total_exposure_fraction": 0.03,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BiDirectionalTrendTrackingMaCrossoverConfig(**values)

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = self._config(
            alma_period=18,
            alma_sigma=1.0,
            alma_offset=0.88,
        )
        self.assertEqual(config.alma_period, 18)
        self.assertEqual(config.alma_sigma, 1.0)
        self.assertEqual(config.alma_offset, 0.88)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(
            strategy_values["bar_type"],
        )
        config = BiDirectionalTrendTrackingMaCrossoverConfig(**strategy_values)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.alma_period)
        self.assertGreater(config.order_fraction, 0.0)

    def test_alma_constant_window_returns_constant(self) -> None:
        self.assertAlmostEqual(
            _SignalEngine.alma([7.25] * 18, 18, 0.88, 1.0),
            7.25,
        )

    def test_bullish_and_bearish_state_changes_preserve_long_only_lifecycle(self) -> None:
        engine = _SignalEngine(self._config(alma_period=1))
        initial = engine.update(2.0, 1.0)
        bullish = engine.update(1.0, 3.0)
        unchanged = engine.update(1.0, 3.0)
        bearish = engine.update(3.0, 1.0)

        self.assertFalse(initial.enter_long)
        self.assertFalse(initial.close_long)
        self.assertTrue(bullish.enter_long)
        self.assertFalse(bullish.close_long)
        self.assertFalse(unchanged.enter_long)
        self.assertFalse(unchanged.close_long)
        self.assertFalse(bearish.enter_long)
        self.assertTrue(bearish.close_long)

    def test_initial_ready_bullish_state_enters_long(self) -> None:
        engine = _SignalEngine(self._config(alma_period=2))
        self.assertFalse(engine.update(1.0, 2.0).enter_long)
        signal = engine.update(1.0, 2.0)
        self.assertTrue(signal.enter_long)
        self.assertFalse(signal.close_long)

    def test_discovery_resolves_single_strategy_pair(self) -> None:
        descriptor = resolve_strategy(
            "bi_directional_trend_tracking_ma_crossover",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(
            descriptor.strategy_cls,
            BiDirectionalTrendTrackingMaCrossover,
        )
        self.assertIs(
            descriptor.config_cls,
            BiDirectionalTrendTrackingMaCrossoverConfig,
        )

    def test_managed_sizing_rejects_existing_and_reserved_exposure(self) -> None:
        strategy = BiDirectionalTrendTrackingMaCrossover(self._config(initial_capital=100.0))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        for gross, reserved in ((1000.0, 0.0), (0.0, 1000.0)):
            output = StringIO()
            with patch(
                "strategies.bi_directional_trend_tracking_ma_crossover.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["event"], "order_sizing.rejected")

    def test_managed_flat_sizing_uses_current_equity(self) -> None:
        strategy = BiDirectionalTrendTrackingMaCrossover(self._config(initial_capital=100.0))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with patch(
            "strategies.bi_directional_trend_tracking_ma_crossover.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 0.15)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")

    def test_short_position_closes_before_deferred_long_entry(self) -> None:
        strategy = BiDirectionalTrendTrackingMaCrossover(self._config())
        strategy.instrument = SimpleNamespace()
        short_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: True,
            is_flat=lambda _instrument: False,
        )
        bar = SimpleNamespace(
            bar_type=strategy.config.bar_type,
            open=SimpleNamespace(as_double=lambda: 10.0),
            close=SimpleNamespace(as_double=lambda: 11.0),
        )
        with (
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(strategy._signals, "update", return_value=SimpleNamespace(enter_long=True, close_long=False)),
            patch.object(BiDirectionalTrendTrackingMaCrossover, "portfolio", new_callable=PropertyMock, return_value=short_portfolio),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter_long") as enter,
        ):
            strategy.on_bar(bar)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter.assert_not_called()
            self.assertTrue(strategy._pending_long)

        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: True,
        )
        with (
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(strategy._signals, "update", return_value=SimpleNamespace(enter_long=False, close_long=False)),
            patch.object(BiDirectionalTrendTrackingMaCrossover, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_enter_long") as enter,
        ):
            strategy.on_bar(bar)
        enter.assert_called_once_with(11.0)
        self.assertFalse(strategy._pending_long)


if __name__ == "__main__":
    unittest.main()
