import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.commodity_selection_index import CommoditySelectionIndex
from strategies.commodity_selection_index import CommoditySelectionIndexConfig
from strategies.commodity_selection_index.strategy import _position_signal


class CommoditySelectionIndexTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = CommoditySelectionIndexConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            point_value=50.0,
            margin=3000.0,
            commission=10.0,
            length=14,
            trade_reverse=False,
        )

        self.assertEqual(float(config.point_value), 50.0)
        self.assertEqual(float(config.margin), 3000.0)
        self.assertEqual(float(config.commission), 10.0)
        self.assertEqual(int(config.length), 14)
        self.assertFalse(config.trade_reverse)

    def test_signal_direction_and_equality_match_source(self) -> None:
        self.assertEqual(_position_signal(9.0, 10.0, 0, False), 1)
        self.assertEqual(_position_signal(11.0, 10.0, 1, False), -1)
        self.assertEqual(_position_signal(10.0, 10.0, -1, False), -1)
        self.assertEqual(_position_signal(9.0, 10.0, 0, True), -1)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = CommoditySelectionIndexConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(int(config.length), 0)
        self.assertGreaterEqual(int(config.warmup_days) * 24, int(config.length) * 4)

    def test_package_exports_and_discovery(self) -> None:
        descriptor = resolve_strategy("commodity_selection_index", strategies_root=Path(__file__).parents[2])

        self.assertIs(descriptor.strategy_cls, CommoditySelectionIndex)
        self.assertIs(descriptor.config_cls, CommoditySelectionIndexConfig)


if __name__ == "__main__":
    unittest.main()


class V3SizingTests(unittest.TestCase):
    """校验持仓、预留挂单和权益缩水都会拒绝第二笔开仓。"""

    def test_existing_exposure_or_reserved_order_rejects_opening(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.commodity_selection_index.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.1,
                                   max_total_exposure_fraction=0.1,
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
        module = import_module("strategies.commodity_selection_index.strategy")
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
