import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_timeframe_stochastic_momentum_trading_strategy import (
    DualTimeframeStochasticMomentumTradingStrategy,
)
from strategies.dual_timeframe_stochastic_momentum_trading_strategy import (
    DualTimeframeStochasticMomentumTradingStrategyConfig,
)


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualTimeframeStochasticMomentumTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
            stoch_period=14,
            stoch_k_smoothing=3,
            stoch_d_period=3,
            oversold_level=20.0,
            overbought_level=80.0,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
        )
        strategy = DualTimeframeStochasticMomentumTradingStrategy(config)
        self.assertEqual(int(strategy.config.stoch_period), 14)

    def test_source_signal_direction_and_strict_thresholds(self):
        signal = DualTimeframeStochasticMomentumTradingStrategy.entry_signals
        self.assertEqual(
            signal(
                cross_up=True,
                cross_down=False,
                k=19.9,
                oversold_level=20.0,
                overbought_level=80.0,
            ),
            (True, False),
        )
        self.assertEqual(
            signal(
                cross_up=False,
                cross_down=True,
                k=80.1,
                oversold_level=20.0,
                overbought_level=80.0,
            ),
            (False, True),
        )
        self.assertEqual(
            signal(
                cross_up=True,
                cross_down=False,
                k=20.0,
                oversold_level=20.0,
                overbought_level=80.0,
            ),
            (False, False),
        )

    def test_brackets_match_source_percentages(self):
        strategy = self._strategy()
        strategy._set_bracket(100.0, is_long=True)
        self.assertEqual(strategy._take_profit_price, 102.0)
        self.assertEqual(strategy._stop_price, 99.0)
        strategy._set_bracket(100.0, is_long=False)
        self.assertEqual(strategy._take_profit_price, 98.0)
        self.assertEqual(strategy._stop_price, 101.0)

    def test_indicator_advance_path(self):
        strategy = self._strategy()
        for index in range(30):
            close = 100.0 + (index % 7)
            bar = Bar(
                bar_type=strategy.config.bar_type,
                open=Price.from_str(f"{close:.2f}"),
                high=Price.from_str(f"{close + 2.0:.2f}"),
                low=Price.from_str(f"{close - 2.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            cross_up, cross_down, k = strategy._advance(bar)
            self.assertIsInstance(cross_up, bool)
            self.assertIsInstance(cross_down, bool)
            self.assertIsInstance(k, float)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = DualTimeframeStochasticMomentumTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        DualTimeframeStochasticMomentumTradingStrategy(config)
        self.assertEqual(market["instrument_id"], strategy_payload["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_payload["bar_type"])

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_timeframe_stochastic_momentum_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(
            descriptor.strategy_cls,
            DualTimeframeStochasticMomentumTradingStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            DualTimeframeStochasticMomentumTradingStrategyConfig,
        )

    @staticmethod
    def _strategy() -> DualTimeframeStochasticMomentumTradingStrategy:
        return DualTimeframeStochasticMomentumTradingStrategy(
            DualTimeframeStochasticMomentumTradingStrategyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str(
                    "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
                ),
            ),
        )


if __name__ == "__main__":
    unittest.main()
