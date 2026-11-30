from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_cross_candle_penetration as package
from strategies.ema_cross_candle_penetration.strategy import EmaCrossCandlePenetration
from strategies.ema_cross_candle_penetration.strategy import EmaCrossCandlePenetrationConfig
from strategies.ema_cross_candle_penetration.strategy import ema_candle_buy_signal
from strategies.ema_cross_candle_penetration.strategy import next_ema


class EmaCrossCandlePenetrationTests(unittest.TestCase):
    def test_config_preserves_source_defaults(self):
        config = EmaCrossCandlePenetrationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.ema_period, 14)
        self.assertEqual(config.body_penetration_ratio, 0.5)
        self.assertEqual(config.max_wick_ratio, 0.4)
        self.assertFalse(hasattr(config, "trade_size"))
        self.assertEqual(config.stop_loss_pct, 10.0)
        self.assertEqual(config.warmup_days, 29)

    def test_ema_uses_first_close_seed_and_pine_alpha(self):
        first = next_ema(None, 100.0, 14)
        second = next_ema(first, 115.0, 14)

        self.assertEqual(first, 100.0)
        self.assertEqual(second, 102.0)

    def test_signal_requires_upward_cross_body_penetration_and_valid_wicks(self):
        signal = ema_candle_buy_signal(
            open_price=99.0,
            high=105.0,
            low=98.0,
            close=104.0,
            ema=101.0,
            previous_close=99.0,
            previous_ema=100.0,
            body_penetration_ratio=0.5,
            max_wick_ratio=0.4,
        )

        self.assertTrue(signal)

    def test_signal_rejects_each_source_failure_case(self):
        base = {
            "open_price": 99.0,
            "high": 105.0,
            "low": 98.0,
            "close": 104.0,
            "ema": 101.0,
            "previous_close": 99.0,
            "previous_ema": 100.0,
            "body_penetration_ratio": 0.5,
            "max_wick_ratio": 0.4,
        }

        cases = [
            {"open_price": 104.5},
            {"previous_close": 101.0},
            {"ema": 102.0},
            {"high": 110.0},
            {"high": 100.0, "low": 100.0},
        ]
        for overrides in cases:
            values = base | overrides
            with self.subTest(overrides=overrides):
                self.assertFalse(ema_candle_buy_signal(**values))

    def test_first_bar_cannot_cross_without_previous_values(self):
        self.assertFalse(
            ema_candle_buy_signal(
                open_price=99.0,
                high=105.0,
                low=98.0,
                close=104.0,
                ema=101.0,
                previous_close=None,
                previous_ema=None,
                body_penetration_ratio=0.5,
                max_wick_ratio=0.4,
            ),
        )

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [EmaCrossCandlePenetrationConfig])
        self.assertEqual(strategies, [EmaCrossCandlePenetration])


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ema_cross_candle_penetration import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaCrossCandlePenetrationConfig(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaCrossCandlePenetration._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    three = _size(_sizing_stub(leverage=3.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(three) == pytest.approx(3 * cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema-cross-candle-penetration"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=_price(high), low=_price(low), close=_price(close))


def _bar_stub(*, long=False, signal=False, pending=False, avg=100.0, strategy_positions=None):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [SimpleNamespace(avg_px_open=avg)] if long else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            state["positions"] if strategy_positions is None or "strategy_id" not in kw
            else strategy_positions)),
        _exit_pending=False,
        _update_signal=lambda bar: signal,
        _has_exposure_or_pending_order=lambda: state["long"] or state["pending"],
        _qty=lambda price: calls.append(("size", price)) or 1.5,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"], order["quantity"])),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(EmaCrossCandlePenetration, name), stub))
    return stub, calls, state


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=True)
    EmaCrossCandlePenetration.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("size", 100.0), ("submit", OrderSide.BUY, 1.5)]


def test_signal_while_long_or_pending_does_not_open():
    stub, calls, _ = _bar_stub(long=True, signal=True)
    EmaCrossCandlePenetration.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signal=True)
    EmaCrossCandlePenetration.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_stop_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(long=True, avg=100.0)
    EmaCrossCandlePenetration.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    EmaCrossCandlePenetration.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(long=False, positions=[], pending=True)
    stub._update_signal = lambda bar: True
    EmaCrossCandlePenetration.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is True and ("size", 95.0) not in calls
    state["pending"] = False
    EmaCrossCandlePenetration.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY, 1.5)


def test_restart_position_is_protected_by_avg_px_open_stop():
    # A position found after restart has no local state; the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg=2000.0)
    EmaCrossCandlePenetration.on_bar(stub, _market_bar(2010.0, 1800.0, 1850.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_long_without_strategy_position_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, strategy_positions=[])
    EmaCrossCandlePenetration.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), signal_bar_type=SIGNAL_BAR,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)),
    )
    EmaCrossCandlePenetration.on_stop(stub)
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.3},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCrossCandlePenetration(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaCrossCandlePenetration(_config())
    c = strategy.config
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"]["venue_variants"].values():
        for v in variant["venues"].values():
            assert v.get("default_leverage", 1.0) == c.leverage
            assert v["starting_balance"] == c.initial_capital
    # Legacy 1 ETH at the 2026-05-22..08-19 median close 1860.175 on 10000 x 1.
    assert c.order_fraction == pytest.approx(1860.175 / 10000.0, abs=1e-4)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    assert {d["name"] for d in manifest["parameter_definitions"]} == set(preset["strategy"])
    assert {"position_control", "risk_exit"} <= {r["kind"] for r in manifest["risk_controls"]}
