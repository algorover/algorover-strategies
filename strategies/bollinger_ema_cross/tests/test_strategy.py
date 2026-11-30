import json
import inspect
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.bollinger_ema_cross import BollingerEmaCross
from strategies.bollinger_ema_cross import BollingerEmaCrossConfig
from strategies.bollinger_ema_cross.strategy import crossover, crossunder


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def make_bar(bar_type: BarType, close: float, timestamp: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close:.2f}"),
        low=Price.from_str(f"{close:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class BollingerEmaCrossTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = BollingerEmaCrossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sma_period=20,
            ema_period=9,
            initial_capital=100000.0, leverage=1.0, order_fraction=1.0,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=5.0,
            warmup_days=30,
        )
        self.assertEqual(config.sma_period, 20)
        self.assertEqual(config.ema_period, 9)
        self.assertEqual(config.order_fraction, 1.0)

    def test_signal_helpers_match_pine_crosses(self) -> None:
        self.assertTrue(crossover(9.0, 10.0, 11.0, 10.0))
        self.assertFalse(crossover(11.0, 10.0, 12.0, 10.0))
        self.assertTrue(crossunder(11.0, 10.0, 9.0, 10.0))
        self.assertFalse(crossunder(9.0, 10.0, 8.0, 10.0))

    def test_numeric_signal_path_emits_buy_and_sell(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = BollingerEmaCrossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            sma_period=3,
            ema_period=2,
            initial_capital=100000.0, leverage=1.0, order_fraction=1.0,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=5.0,
        )
        strategy = BollingerEmaCross(config)
        signals = []
        for timestamp, close in enumerate([10, 10, 10, 9, 12, 12, 8]):
            result = strategy._advance(make_bar(bar_type, close, timestamp), trade=True)
            if result is not None:
                signals.append(result)
        self.assertIn((True, False), signals)
        self.assertIn((False, True), signals)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = document["strategy"]
        config = BollingerEmaCrossConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            sma_period=strategy_data["sma_period"],
            ema_period=strategy_data["ema_period"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, max(config.sma_period, config.ema_period))

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy("bollinger_ema_cross", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, BollingerEmaCross)
        self.assertIs(descriptor.config_cls, BollingerEmaCrossConfig)

    def test_managed_sizing_and_safe_exit_topology(self) -> None:
        source = inspect.getsource(BollingerEmaCross)
        self.assertIn("sizing_snapshot(self, price)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)


if __name__ == "__main__":
    unittest.main()
