import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.atr_breakout_etf import AtrBreakoutEtf, AtrBreakoutEtfConfig
from strategies.atr_breakout_etf.strategy import _Signals


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("100.0"),
        ts_event=ts,
        ts_init=ts,
    )


def _config(**overrides) -> AtrBreakoutEtfConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        "initial_capital": 100_000,
        "order_fraction": 1.0,
    }
    values.update(overrides)
    return AtrBreakoutEtfConfig(**values)


class AtrBreakoutEtfTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = _config(
            breakout_lookback=20,
            atr_period=14,
            stop_loss_atr_multiplier=2.0,
            take_profit_atr_multiplier=1.0,
            trailing_stop_atr_multiplier=3.5,
            trailing_lookback=4,
            max_sequel_trades=1.0,
            trade_long=True,
            trade_short=False,
        )
        self.assertEqual(config.breakout_lookback, 20)
        self.assertEqual(config.take_profit_atr_multiplier, 1.0)
        self.assertTrue(config.trade_long)
        self.assertFalse(config.trade_short)

    def test_high_crossover_emits_long_entry(self) -> None:
        strategy = AtrBreakoutEtf(_config(breakout_lookback=3, atr_period=2))
        bars = [
            _bar(10.0, 8.0, 9.0, 1),
            _bar(11.0, 9.0, 10.0, 2),
            _bar(9.0, 8.5, 8.8, 3),
            _bar(12.0, 10.0, 11.0, 4),
        ]
        signals = [strategy._advance(bar) for bar in bars]
        self.assertFalse(signals[2].long_entry)
        self.assertTrue(signals[3].long_entry)
        self.assertFalse(signals[3].short_entry)

    def test_low_crossunder_resets_long_sequence(self) -> None:
        strategy = AtrBreakoutEtf(_config(breakout_lookback=3, atr_period=2))
        bars = [
            _bar(10.0, 8.0, 9.0, 1),
            _bar(11.0, 7.0, 8.0, 2),
            _bar(10.0, 9.0, 9.5, 3),
            _bar(9.0, 6.0, 7.0, 4),
        ]
        signals = [strategy._advance(bar) for bar in bars]
        self.assertTrue(signals[3].short_entry)
        self.assertEqual(strategy._open_long_count, 0)
        self.assertEqual(strategy._open_short_count, 1)

    def test_fixed_stop_uses_entry_atr_distance(self) -> None:
        strategy = AtrBreakoutEtf(_config(stop_loss_atr_multiplier=2.0))
        strategy._set_fixed_stop(entry=100.0, atr=3.0, is_long=True)
        self.assertEqual(strategy._fixed_stop_price, 94.0)
        self.assertTrue(strategy._fixed_stop_hit(high=101.0, low=93.0, is_long=True, is_short=False))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = AtrBreakoutEtfConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "atr_breakout_etf",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, AtrBreakoutEtfConfig)
        self.assertIs(descriptor.strategy_cls, AtrBreakoutEtf)

    def test_leverage_scales_target_notional(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
            max_equivalent_leverage=5.0,
        )
        one = capital_fraction_decision(leverage=1.0, **kwargs)
        two = capital_fraction_decision(leverage=2.0, **kwargs)
        self.assertEqual(two.target_notional, one.target_notional * 2)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            max_equivalent_leverage=1.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=100_000.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=100_000.0, **kwargs)

    def test_fixed_stop_flatten_skips_entry_sizing(self) -> None:
        strategy = AtrBreakoutEtf(_config())
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._fixed_stop_hit = lambda **_kwargs: True
        strategy._advance = lambda _bar: _Signals(False, False, False, False, 1.0)
        sized: list[float] = []
        closed: list[tuple[object, dict[str, object]]] = []
        strategy._quantity = lambda price: sized.append(price)
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        strategy.cancel_all_orders = lambda _instrument_id: None
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(101.0, 99.0, 100.0, 1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(sized, [])


if __name__ == "__main__":
    unittest.main()
