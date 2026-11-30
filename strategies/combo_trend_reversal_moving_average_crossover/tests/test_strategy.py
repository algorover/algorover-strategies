import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.combo_trend_reversal_moving_average_crossover import (
    ComboTrendReversalMovingAverageCrossover,
    ComboTrendReversalMovingAverageCrossoverConfig,
)
from strategies.combo_trend_reversal_moving_average_crossover.strategy import (
    bill_williams_state,
    combined_signal,
    reversal123_state,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class SignalTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = ComboTrendReversalMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            long_length=13,
            medium_length=8,
            short_length=5,
            long_offset=8,
            medium_offset=5,
            short_offset=3,
            trade_reverse=False,
        )
        self.assertEqual(config.stochastic_period, 14)
        self.assertEqual(config.long_offset, 8)
        self.assertFalse(config.trade_reverse)

    def test_reversal_state_transitions_and_sticks(self) -> None:
        self.assertEqual(
            reversal123_state((98.0, 100.0, 101.0), fast=60.0, slow=70.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal123_state((102.0, 100.0, 99.0), fast=40.0, slow=30.0, level=50.0, previous=1),
            -1,
        )
        self.assertEqual(
            reversal123_state((100.0, 101.0, 102.0), fast=40.0, slow=50.0, level=50.0, previous=-1),
            -1,
        )

    def test_average_state_and_combination(self) -> None:
        long_state = bill_williams_state(
            close=110.0,
            long_average=100.0,
            medium_average=102.0,
            short_average=105.0,
            previous=0,
        )
        short_state = bill_williams_state(
            close=90.0,
            long_average=100.0,
            medium_average=98.0,
            short_average=95.0,
            previous=long_state,
        )
        self.assertEqual(long_state, 1)
        self.assertEqual(short_state, -1)
        self.assertEqual(combined_signal(1, 1, trade_reverse=False), 1)
        self.assertEqual(combined_signal(1, -1, trade_reverse=False), 0)
        self.assertEqual(combined_signal(-1, -1, trade_reverse=True), 1)

    def test_displaced_averages_delay_signal_readiness(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = ComboTrendReversalMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
        )
        strategy = ComboTrendReversalMovingAverageCrossover(config)
        for index in range(20):
            close = 100.0 + index
            self.assertIsNone(
                strategy._advance(
                    _bar(bar_type, close + 1.0, close - 1.0, close, index),
                    trade=False,
                ),
            )
        result = strategy._advance(
            _bar(bar_type, 122.0, 120.0, 121.0, 20),
            trade=False,
        )
        self.assertIsNotNone(result)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = dict(payload["strategy"])
        strategy_config["instrument_id"] = InstrumentId.from_str(
            strategy_config["instrument_id"],
        )
        strategy_config["bar_type"] = BarType.from_str(strategy_config["bar_type"])
        config = ComboTrendReversalMovingAverageCrossoverConfig(**strategy_config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        markets = payload["backtest"]["markets"]
        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(markets[0]["bar_type"], str(config.bar_type))
        self.assertGreaterEqual(config.warmup_days * 24, config.long_length + config.long_offset)


if __name__ == "__main__":
    unittest.main()


class V3SizingTests(unittest.TestCase):
    """校验持仓、预留挂单和权益缩水都会拒绝第二笔开仓。"""

    def test_existing_exposure_or_reserved_order_rejects_opening(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.combo_trend_reversal_moving_average_crossover.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.3,
                                   max_total_exposure_fraction=0.3,
                                   max_equivalent_leverage=1.0,
                                   instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None,
                                       min_notional=None, make_qty=Mock()),
        )
        for equity, gross, reserved in ((100000.0, 100000.0, 0.0),
                                        (100000.0, 0.0, 100000.0),
                                        (50000.0, 50000.0, 0.0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved), \
                 patch.object(module, "sizing_snapshot", return_value=(equity, gross, reserved)), \
                 patch.object(module, "emit_order_sizing_rejection") as rejected:
                self.assertIsNone(cls._quantity(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs["error"].code.value,
                                 "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")


class V3RebalanceTests(unittest.TestCase):
    """反手先平旧仓，平仓失败则下根实时 bar 重试。"""

    def test_reverse_waits_for_real_flat_and_retries(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.combo_trend_reversal_moving_average_crossover.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        state = {"long": False, "short": True}
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            _pending_orders=lambda: [], close_all_positions=Mock(), _enter=Mock(),
        )
        cls._rebalance(fake, 1, 100.0)
        cls._rebalance(fake, 1, 100.0)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        fake._enter.assert_not_called()
        state["short"] = False
        cls._rebalance(fake, 1, 100.0)
        fake._enter.assert_called_once()
