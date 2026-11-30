import inspect
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.runtime_events import decode_runtime_event, encode_order_sizing_rejection

from strategies.ath_pullback_eighty_reclaim_long import AthPullbackEightyReclaimLong, AthPullbackEightyReclaimLongConfig


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _config(**overrides) -> AthPullbackEightyReclaimLongConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100_000,
        "order_fraction": 0.3,
        "max_total_exposure_fraction": 0.3,
        "max_equivalent_leverage": 1.0,
    }
    values.update(overrides)
    return AthPullbackEightyReclaimLongConfig(**values)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        strategy = AthPullbackEightyReclaimLong(_config())
        self.assertIsNotNone(strategy.config)
        self.assertEqual(strategy.config.stop_loss_pct, 8.0)
        self.assertEqual(strategy.config.order_fraction, 0.3)

    def test_advance_runs_without_exception(self) -> None:
        strategy = AthPullbackEightyReclaimLong(_config())
        price = 100.0
        for i in range(260):
            price += 1.2 if i % 3 == 0 else -0.4
            strategy._advance(
                _bar(price - 0.5, price + 1.0, price - 1.0, price, i * 3_600_000_000_000),
                trade=False,
            )

    def test_leverage_scales_target_notional(self) -> None:
        base = capital_fraction_decision(
            initial_capital=100_000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=1.0,
            price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
            current_gross_exposure=0.0, reserved_open_order_exposure=0.0,
        )
        leveraged = capital_fraction_decision(
            initial_capital=100_000.0, leverage=2.0, order_fraction=0.3,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=2.0,
            price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
            current_gross_exposure=0.0, reserved_open_order_exposure=0.0,
        )
        self.assertAlmostEqual(leveraged.target_notional, base.target_notional * 2.0)

    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError) as ctx:
            capital_fraction_decision(
                initial_capital=100_000.0, leverage=1.0, order_fraction=0.3,
                max_total_exposure_fraction=0.3, max_equivalent_leverage=1.0,
                price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
                current_gross_exposure=100000.0, reserved_open_order_exposure=0.0,
            )
        payload = decode_runtime_event(
            encode_order_sizing_rejection(
                strategy_slug="ath-pullback-eighty-reclaim-long",
                error=ctx.exception,
                instrument_id="BTCUSDT-PERP.BINANCE",
            ),
        )
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_reserved_opening_order_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100_000.0, leverage=1.0, order_fraction=0.3,
                max_total_exposure_fraction=0.3, max_equivalent_leverage=1.0,
                price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
                current_gross_exposure=0.0, reserved_open_order_exposure=100000.0,
            )

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        strategy = AthPullbackEightyReclaimLong(_config(stop_loss_pct=5.0))
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: {"buy": False, "close": False}
        strategy._entry_price = 100.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_make_bar(94.0, index=1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)

    def test_exits_do_not_call_entry_sizing(self) -> None:
        source = inspect.getsource(AthPullbackEightyReclaimLong._flatten_if_risk_exit)
        self.assertNotIn("capital_fraction_decision", source)
        self.assertIn("reduce_only=True", source)


if __name__ == "__main__":
    unittest.main()
