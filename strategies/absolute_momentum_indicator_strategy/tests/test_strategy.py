import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.absolute_momentum_indicator_strategy import AbsoluteMomentumIndicatorStrategy
from strategies.absolute_momentum_indicator_strategy import AbsoluteMomentumIndicatorStrategyConfig
from strategies.absolute_momentum_indicator_strategy.strategy import absolute_momentum
from strategies.absolute_momentum_indicator_strategy.strategy import desired_position


class AbsoluteMomentumIndicatorStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = AbsoluteMomentumIndicatorStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.30,
            length=9,
            top_band=70.0,
            low_band=20.0,
            reverse=False,
            warmup_days=10,
        )
        strategy = AbsoluteMomentumIndicatorStrategy(config)
        self.assertEqual(strategy.config.length, 9)
        self.assertEqual(strategy.config.top_band, 70.0)
        self.assertEqual(strategy.config.low_band, 20.0)
        self.assertFalse(strategy.config.reverse)

    def test_absolute_momentum_matches_fmz_formula(self):
        closes = [100.0, 103.0, 101.0, 106.0]
        self.assertAlmostEqual(absolute_momentum(closes, 3), 60.0)
        self.assertIsNone(absolute_momentum([100.0, 100.0, 100.0], 2))
        self.assertIsNone(absolute_momentum([100.0, 101.0], 2))

    def test_position_state_uses_thresholds_and_holds_between_them(self):
        self.assertEqual(desired_position(71.0, 0, 70.0, 20.0, False), -1)
        self.assertEqual(desired_position(50.0, -1, 70.0, 20.0, False), -1)
        self.assertEqual(desired_position(19.0, -1, 70.0, 20.0, False), 1)
        self.assertEqual(desired_position(19.0, -1, 70.0, 20.0, True), -1)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = AbsoluteMomentumIndicatorStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            length=strategy_values["length"],
            top_band=strategy_values["top_band"],
            low_band=strategy_values["low_band"],
            reverse=strategy_values["reverse"],
            warmup_days=strategy_values["warmup_days"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            max_hold_bars=strategy_values["max_hold_bars"],
        )
        self.assertGreater(config.top_band, config.low_band)
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy_values["bar_type"],
        )

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "absolute_momentum_indicator_strategy",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, AbsoluteMomentumIndicatorStrategy)
        self.assertIs(descriptor.config_cls, AbsoluteMomentumIndicatorStrategyConfig)

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import PropertyMock, patch

        from nautilus_trader.model.data import Bar
        from nautilus_trader.model.objects import Price, Quantity

        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        strategy = AbsoluteMomentumIndicatorStrategy(
            AbsoluteMomentumIndicatorStrategyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=5.0,
                max_hold_bars=100,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar: 0
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        ts = 86_400_000_000_000
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str("94.00"),
            high=Price.from_str("94.00"),
            low=Price.from_str("94.00"),
            close=Price.from_str("94.00"),
            volume=Quantity.from_str("1.0"),
            ts_event=ts,
            ts_init=ts,
        )
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)


if __name__ == "__main__":
    unittest.main()
