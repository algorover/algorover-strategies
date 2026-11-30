import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ssl_exit_arrow_atr_bracket_flip import (
    SslExitArrowAtrBracketFlip,
    SslExitArrowAtrBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = SslExitArrowAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = SslExitArrowAtrBracketFlip(config)
        self.assertEqual(strategy.config.exit_length, 15)

    def test_advance_numeric_path(self) -> None:
        config = SslExitArrowAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            exit_length=5,
            ssl_baseline_length=8,
            atr_length=5,
        )
        strategy = SslExitArrowAtrBracketFlip(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(40):
            close += 0.05
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.02:.2f}"),
                high=Price.from_str(f"{close + 0.5:.2f}"),
                low=Price.from_str(f"{close - 0.5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertIsNotNone(strategy._exit.exit_line)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(STRATEGY_CLASS, SIZING_METHOD)(stub, 100.0, **kwargs)
    assert reader.call_count == 1
    assert reader.call_args.args == (stub.portfolio, stub.cache, [stub.config.instrument_id])
    assert reader.call_args.kwargs["fallback_price"] == 100.0
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLASS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ssl_exit_arrow_atr_bracket_flip import strategy as strategy_module  # noqa: E402

STRATEGY_CLASS = SslExitArrowAtrBracketFlip
CONFIG_CLASS = SslExitArrowAtrBracketFlipConfig
SIZING_METHOD = "_qty"
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
S = SslExitArrowAtrBracketFlip


def test_same_bar_legs_exclude_prior_legs_and_count_them_once(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    budget = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    prior = (("O-1", 0.2 * budget), ("O-2", 0.4 * budget))
    snapshot = SimpleNamespace(current_equity=cfg.initial_capital, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        last = S._qty(stub, 100.0, 0.4, prior)
    assert reader.call_args.kwargs["exclude_order_ids"] == ("O-1", "O-2")
    assert float(last) == pytest.approx(0.4 * budget / 200.0, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["context"]["reserved_open_order_exposure"] == pytest.approx(0.6 * budget)
    # A further leg beyond the source budget no longer fits the envelope.
    extra = prior + (("O-3", 0.4 * budget),)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        assert S._qty(stub, 100.0, 0.4, extra) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _dca_stub(sizes):
    submitted, sized = [], []
    stub = SimpleNamespace(
        instrument=SimpleNamespace(multiplier=1),
        config=SimpleNamespace(dca1_exit_pct=20.0, dca2_exit_pct=40.0, dca3_exit_pct=40.0),
    )
    stub._leg_percents = MethodType(S._leg_percents, stub)

    def fake_qty(price, multiplier, prior):
        sized.append((price, multiplier, prior))
        return sizes[len(sized) - 1]

    def fake_limit(trade_id, side, price, quantity):
        submitted.append((side, price, quantity))
        return f"O-{len(submitted)}"

    stub._qty = fake_qty
    stub._submit_limit = fake_limit
    return stub, submitted, sized


def test_dca_legs_sized_per_leg_with_prior_notional():
    stub, submitted, sized = _dca_stub([1.0, 2.0, 2.0])
    S._submit_dca(stub, INSTRUMENT, OrderSide.BUY, 100.0, (99.0, 97.0, 93.0))
    assert [s[1] for s in sized] == [0.2, 0.4, 0.4]
    assert sized[1][2] == (("O-1", 100.0),)
    assert sized[2][2] == (("O-1", 100.0), ("O-2", 200.0))
    assert [s[0] for s in submitted] == [OrderSide.BUY] * 3


def test_short_leg_notional_uses_higher_limit_price_and_rejection_stops_legs():
    stub, submitted, sized = _dca_stub([1.0, None, 2.0])
    S._submit_dca(stub, INSTRUMENT, OrderSide.SELL, 100.0, (101.0, 103.0, 107.0))
    assert len(submitted) == 1 and len(sized) == 2
    assert sized[1][2] == (("O-1", 101.0),)


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
              open_positions=None, atr=2.0, long_stop=None, short_stop=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    holder = {"positions": positions if open_positions is None else open_positions,
              "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), _exit_pending=False, _armed=None,
        _in_ssl_long=long, _in_ssl_short=short, _long_stop=long_stop, _short_stop=short_stop,
        _pending_entry_ids=set(), _atr=SimpleNamespace(value=atr),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_atr_multiplier=1.8),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _has_pending=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_long_dca=lambda i, close, atr: calls.append(("dca", OrderSide.BUY, close, atr)),
        _submit_short_dca=lambda i, close, atr: calls.append(("dca", OrderSide.SELL, close, atr)),
    )
    for name in ("_rebuild_stop", "_latch_exit", "_is_flat", "_submit_armed"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, holder


def _market_bar(high, low):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_atr_stop_hit_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, long_stop=95.0)
    assert S._check_stop(stub, _market_bar(101.0, 95.01)) is False and calls == []
    assert S._check_stop(stub, _market_bar(101.0, 95.0)) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._long_stop is None and not stub._in_ssl_long


def test_restart_rebuilds_missing_stop_from_average_entry_and_atr():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, atr=2.0)
    assert S._check_stop(stub, _market_bar(103.5, 99.0)) is False
    assert stub._short_stop == pytest.approx(103.6) and calls == []
    assert S._check_stop(stub, _market_bar(103.6, 99.0)) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("kwargs", [{"atr": None}, {"open_positions": []}])
def test_restart_without_atr_or_position_record_exits(kwargs):
    stub, calls, _ = _bar_stub(long=True, **kwargs)
    assert S._check_stop(stub, _market_bar(101.0, 99.0)) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, holder = _bar_stub(pending=True)
    stub._exit_pending = True
    assert S._check_stop(stub, _market_bar(101.0, 99.0)) is True
    holder["pending"] = False
    assert S._check_stop(stub, _market_bar(101.0, 99.0)) is False
    assert stub._exit_pending is False


def test_reversal_legs_wait_until_flat_without_pending_orders():
    stub, calls, holder = _bar_stub(short=True)
    stub._armed = (OrderSide.BUY, 100.0, 2.0)
    S._submit_armed(stub)
    assert calls == [] and stub._armed is not None  # old short still open
    holder["positions"] = []
    holder["pending"] = True
    S._submit_armed(stub)
    assert calls == []  # stale legs still cancelling
    holder["pending"] = False
    S._submit_armed(stub)
    assert calls == [("dca", OrderSide.BUY, 100.0, 2.0)] and stub._armed is None


def test_latched_exit_never_submits_armed_legs():
    stub, calls, holder = _bar_stub()
    holder["positions"] = []
    stub._armed = (OrderSide.SELL, 100.0, 2.0)
    stub._exit_pending = True
    S._submit_armed(stub)
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_atr_multiplier": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_on_bar_reversal_closes_reduce_only_and_defers_new_legs():
    stub, calls, holder = _bar_stub(short=True, short_stop=150.0)
    stub.signal_bar_type = BAR
    stub.cache.orders_open = lambda **kw: []
    stub._advance = lambda bar, trade: (1, True, True)
    for name in ("_check_stop", "_close_long_legs", "_close_short_legs",
                 "_cancel_all_entries", "_sync_ssl_state"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    bar = SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: 101.0),
                          low=SimpleNamespace(as_double=lambda: 99.0),
                          close=SimpleNamespace(as_double=lambda: 100.0))
    S.on_bar(stub, bar)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._armed == (OrderSide.BUY, 100.0, 2.0) and stub._in_ssl_long is True
    assert stub._long_stop == pytest.approx(100.0 - 2.0 * 1.8)
    holder["positions"] = []
    S.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("dca", OrderSide.BUY, 100.0, 2.0)
