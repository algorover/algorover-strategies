import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_moving_average_line_capture_strategy import DualMovingAverageLineCapture
from strategies.dual_moving_average_line_capture_strategy import (
    DualMovingAverageLineCaptureConfig,
)
from strategies.dual_moving_average_line_capture_strategy.strategy import bollinger_bands
from strategies.dual_moving_average_line_capture_strategy.strategy import bracket_prices
from strategies.dual_moving_average_line_capture_strategy.strategy import crossed_above
from strategies.dual_moving_average_line_capture_strategy.strategy import crossed_below


class DualMovingAverageLineCaptureTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(issubclass(DualMovingAverageLineCaptureConfig, StrategyConfig))
        self.assertTrue(issubclass(DualMovingAverageLineCapture, Strategy))

    def test_source_defaults_with_explicit_config(self) -> None:
        config = DualMovingAverageLineCaptureConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.bb_period, 20)
        self.assertEqual(config.bb_multiplier, 0.38)
        self.assertEqual(config.ema_period, 80)
        self.assertEqual(config.highest_high_period, 7)
        self.assertEqual(config.lowest_low_period, 7)
        self.assertEqual(config.target_factor, 1.6)
        self.assertTrue(config.ema_trend)
        self.assertFalse(config.crossover_check)
        self.assertFalse(config.crossunder_check)
        self.assertTrue(config.inside_bar_pattern_check)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = DualMovingAverageLineCaptureConfig(**strategy)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_bollinger_bands_use_population_deviation(self) -> None:
        middle, upper, lower = bollinger_bands([1.0, 2.0, 3.0], 2.0)
        self.assertEqual(middle, 2.0)
        self.assertAlmostEqual(upper, 2.0 + 2.0 * (2.0 / 3.0) ** 0.5)
        self.assertAlmostEqual(lower, 2.0 - 2.0 * (2.0 / 3.0) ** 0.5)

    def test_crosses_are_strict_on_the_current_bar(self) -> None:
        self.assertTrue(crossed_above(10.0, 10.0, 11.0, 10.5))
        self.assertFalse(crossed_above(10.1, 10.0, 11.0, 10.5))
        self.assertTrue(crossed_below(10.0, 10.0, 9.0, 9.5))
        self.assertFalse(crossed_below(9.9, 10.0, 9.0, 9.5))

    def test_bracket_prices_preserve_risk_multiple_direction(self) -> None:
        self.assertEqual(
            bracket_prices(OrderSide.BUY, 100.0, 105.0, 90.0, 1.6),
            (90.0, 116.0),
        )
        self.assertEqual(
            bracket_prices(OrderSide.SELL, 100.0, 110.0, 95.0, 1.6),
            (110.0, 84.0),
        )


if __name__ == "__main__":
    unittest.main()


# --- Restart protection ------------------------------------------------------------

from types import MethodType, SimpleNamespace  # noqa: E402

from strategies.dual_moving_average_line_capture_strategy import strategy as strategy_module  # noqa: E402

INSTRUMENT = "ETHUSDT-PERP.BINANCE"
CLS = DualMovingAverageLineCapture


def _restart_stub(*, long=True, orders=(), inflight=False, positions=None, flat=False):
    calls = []
    state = {"flat": flat, "orders": list(orders), "inflight": inflight}
    position = SimpleNamespace(is_long=long)
    stub = SimpleNamespace(
        id="S-1", _exit_pending=False, pending_reversal=None,
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long and not state["flat"],
                                  is_net_short=lambda i: not long and not state["flat"]),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [object()] if state["inflight"] else [],
            orders_open=lambda **kw: state["orders"],
            positions_open=lambda **kw: [position] if positions is None else positions,
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_has_pending_orders"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_restart_position_without_resting_stop_or_record_is_latched_closed():
    target = SimpleNamespace(is_reduce_only=True, order_type=strategy_module.OrderType.LIMIT)
    for kwargs in ({"orders": [target]}, {"positions": []}):
        stub, calls, state = _restart_stub(**kwargs)
        assert CLS._restart_guard(stub) is True
        assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
        state["flat"] = True
        state["orders"] = []
        assert CLS._restart_guard(stub) is False and stub._exit_pending is False
    stop = SimpleNamespace(is_reduce_only=True, order_type=strategy_module.OrderType.STOP_MARKET)
    for present in (_restart_stub(orders=[stop]), _restart_stub(inflight=True)):
        assert CLS._restart_guard(present[0]) is False and present[1] == []
