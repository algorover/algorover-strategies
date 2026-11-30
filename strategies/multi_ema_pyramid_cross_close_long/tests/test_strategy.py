import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.multi_ema_pyramid_cross_close_long import (
    MultiEmaPyramidCrossCloseLong,
    MultiEmaPyramidCrossCloseLongConfig,
)


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.strategy = MultiEmaPyramidCrossCloseLong(
            MultiEmaPyramidCrossCloseLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
            )
        )

    def test_config_constructs(self) -> None:
        self.assertEqual(self.strategy.config.order_fraction, 0.075)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(50):
            close += 50.0
            result = self.strategy._advance(close, trade=index >= 39)
            if index < 39:
                self.assertIsNone(result)
            else:
                entries, exits = result
                self.assertEqual(len(entries), 4)
                self.assertEqual(len(exits), 4)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.multi_ema_pyramid_cross_close_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.MultiEmaPyramidCrossCloseLong
CfgCls = strategy_module.MultiEmaPyramidCrossCloseLongConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.075 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.075 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "multi-ema-pyramid-cross-close-long"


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
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.29}, {"max_total_exposure_fraction": 1.2}, {"order_fraction": 0.1}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Legacy account-balance notional_fraction 0.30 split into four tiers at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(7500.0)
    assert notional >= 5.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_last_allowed_tier_succeeds_and_next_tier_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    assert _size(stub, gross=leg * 3) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * 4) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=leg * 3, reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_same_bar_tiers_count_already_submitted_notional(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    assert _size(stub, leg * 3) is not None
    assert _event(capsys)["context"]["reserved_open_order_exposure"] == pytest.approx(leg * 3)
    assert _size(stub, leg * 4) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _bar_stub(*, long=False, pending=False, signals=None, avg=100.0, positions=None, tiers=None,
              qty_result=1.0):
    calls = []
    st = {"long": long, "pending": pending,
          "signals": signals or ([False] * 4, [False] * 4),
          "positions": ([SimpleNamespace(avg_px_open=avg, quantity=4.0, is_long=True)] if long else [])
          if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), signal_bar_type="BT",
        instrument=SimpleNamespace(multiplier=1.0, make_qty=lambda raw, round_down: raw),
        _exit_pending=False, _tier_open=list(tiers or [False] * 4), _tier_qty=[1.0 if t else 0.0 for t in (tiers or [False] * 4)],
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_flat=lambda i: not st["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _advance=lambda close, trade: st["signals"],
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        _qty=lambda price, submitted=0.0: calls.append(("size", price, submitted)) or qty_result,
    )
    for name in ("_latch_exit", "_stop_required", "_open_tier", "_close_tier", "_position_quantity",
                 "_clear_tiers"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _sbar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_same_bar_tiers_are_sized_with_prior_submitted_notional():
    stub, calls, _ = _bar_stub(signals=([True, True, False, False], [False] * 4))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    sizes = [c for c in calls if c[0] == "size"]
    assert sizes == [("size", 100.0, 0.0), ("size", 100.0, 100.0)]
    submits = [c[1] for c in calls if c[0] == "submit"]
    assert [o["order_side"] for o in submits] == [OrderSide.BUY, OrderSide.BUY]
    assert stub._tier_open == [True, True, False, False]


def test_open_tier_is_not_added_twice():
    stub, calls, _ = _bar_stub(long=True, tiers=[True, False, False, False],
                               signals=([True, False, False, False], [False] * 4))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == []


def test_tier_close_sells_recorded_quantity_reduce_only_and_last_tier_closes_all():
    stub, calls, _ = _bar_stub(long=True, tiers=[True, True, False, False],
                               signals=([False] * 4, [True, False, False, False]))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    order = calls[0][1]
    assert order["order_side"] == OrderSide.SELL and order["reduce_only"] is True
    assert order["quantity"] == 1.0
    stub, calls, _ = _bar_stub(long=True, tiers=[True, False, False, False],
                               signals=([False] * 4, [True, False, False, False]))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    stub, calls, st = _bar_stub(long=True, tiers=[True, False, False, False])
    Cls.on_bar(stub, _sbar(101.0, 95.01, 96.0))
    assert calls == []
    Cls.on_bar(stub, _sbar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._tier_open == [False] * 4
    st.update(long=False, positions=[], pending=True, signals=([True] * 4, [False] * 4))
    Cls.on_bar(stub, _sbar(96.0, 95.0, 95.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "size"]
    st["pending"] = False
    Cls.on_bar(stub, _sbar(96.0, 95.0, 95.5))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "size"]


def test_restart_position_without_recorded_tiers_is_closed():
    stub, calls, _ = _bar_stub(long=True)
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg=200.0, tiers=[True, False, False, False])
    Cls.on_bar(stub, _sbar(201.0, 190.0, 195.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
