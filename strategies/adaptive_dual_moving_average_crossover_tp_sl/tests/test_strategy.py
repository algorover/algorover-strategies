import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_dual_moving_average_crossover_tp_sl import (
    AdaptiveDualMovingAverageCrossoverTpSl,
    AdaptiveDualMovingAverageCrossoverTpSlConfig,
)
from strategies.adaptive_dual_moving_average_crossover_tp_sl.strategy import (
    _bracket_prices,
    _crossover_signal,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 0.50:.2f}"),
        low=Price.from_str(f"{close - 0.50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = AdaptiveDualMovingAverageCrossoverTpSlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            initial_capital=100_000,
            order_fraction=1.0,
        )
        self.assertEqual(int(config.short_ma_length), 50)
        self.assertEqual(int(config.long_ma_length), 200)
        self.assertEqual(float(config.take_profit_percent), 2.0)
        self.assertEqual(float(config.stop_loss_percent), 1.0)

    def test_crossover_direction_matches_source(self) -> None:
        self.assertEqual(_crossover_signal(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(_crossover_signal(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(_crossover_signal(101.0, 100.0, 102.0, 101.0), 0)

    def test_brackets_match_long_and_short_source_formulas(self) -> None:
        self.assertEqual(_bracket_prices(100.0, 2.0, 1.0, is_long=True), (102.0, 99.0))
        self.assertEqual(_bracket_prices(100.0, 2.0, 1.0, is_long=False), (98.0, 101.0))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = AdaptiveDualMovingAverageCrossoverTpSlConfig(**strategy_values)
        self.assertLess(int(config.short_ma_length), int(config.long_ma_length))
        self.assertGreater(float(config.take_profit_percent), 0.0)
        self.assertGreater(float(config.stop_loss_percent), 0.0)
        self.assertEqual(config.order_fraction, 0.95)
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "adaptive_dual_moving_average_crossover_tp_sl",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, AdaptiveDualMovingAverageCrossoverTpSl)
        self.assertIs(descriptor.config_cls, AdaptiveDualMovingAverageCrossoverTpSlConfig)

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        config = AdaptiveDualMovingAverageCrossoverTpSlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            leverage=2.0,
            order_fraction=0.25,
        )
        strategy = AdaptiveDualMovingAverageCrossoverTpSl(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            quantity = strategy._qty(100.0)

        self.assertEqual(quantity.as_double(), 5.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 500.0)
        self.assertEqual(payload["context"]["leverage"], 2.0)

    def test_rounding_failure_preserves_order_quantity_invalid_event(self) -> None:
        config = AdaptiveDualMovingAverageCrossoverTpSlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            order_fraction=0.25,
        )
        strategy = AdaptiveDualMovingAverageCrossoverTpSl(config)

        def reject_rounding(raw, round_down):
            raise ValueError("secret-looking arbitrary instrument error")

        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=reject_rounding,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(strategy._qty(100.0))

        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret-looking", output.getvalue())

    def test_exposure_limit_emits_order_sizing_exposure_limit_exceeded(self) -> None:
        config = AdaptiveDualMovingAverageCrossoverTpSlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            leverage=1.0,
            order_fraction=0.5,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1,
        )
        strategy = AdaptiveDualMovingAverageCrossoverTpSl(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(strategy._qty(100.0))
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        strategy = AdaptiveDualMovingAverageCrossoverTpSl(
            AdaptiveDualMovingAverageCrossoverTpSlConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=1.0,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance_signal = lambda close: 0
        strategy._entry_price = 100.0
        strategy._take_profit_price = 200.0
        strategy._stop_loss_price = 1.0
        strategy._hold_bars = 2
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._hold_bars, 0)
        self.assertEqual(strategy._entry_price, 0.0)

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        strategy = AdaptiveDualMovingAverageCrossoverTpSl(
            AdaptiveDualMovingAverageCrossoverTpSlConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=1.0,
                max_hold_bars=168,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance_signal = lambda close: 0
        strategy._entry_price = 100.0
        strategy._take_profit_price = 200.0
        strategy._stop_loss_price = 95.0
        strategy._hold_bars = 1
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(94.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._hold_bars, 0)
        self.assertEqual(strategy._entry_price, 0.0)


if __name__ == "__main__":
    unittest.main()
