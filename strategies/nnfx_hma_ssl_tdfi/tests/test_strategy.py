import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.nnfx_hma_ssl_tdfi import NnfxHmaSslTdfi, NnfxHmaSslTdfiConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = NnfxHmaSslTdfiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = NnfxHmaSslTdfi(config)
        self.assertEqual(strategy.config.hma_length, 20)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.nnfx_hma_ssl_tdfi import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.NnfxHmaSslTdfi
CfgCls = strategy_module.NnfxHmaSslTdfiConfig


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
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "nnfx-hma-ssl-tdfi"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.2}, {"max_total_exposure_fraction": 1.2}, {"sl_multiplier": 0.05}, {"sl_multiplier": 101.0}])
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
    assert profile["shorting_required"] is True
    # Legacy account-balance notional_fraction 0.30 at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(30000.0)
    assert notional >= 20.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("sl_multiplier",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


SIG = {"enter_long": False, "enter_short": False, "exit_long": False, "exit_short": False,
       "atr_check": True, "atr": 2.0}


def _stub(*, long=False, short=False, pending=False, stop=0.0, tp=0.0, **signals):
    calls = []
    st = {"long": long, "short": short, "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        _exit_pending=False, _deferred_entry=None, _stop_price=stop, _take_profit_price=tp,
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_net_short=lambda i: st["short"],
                                  is_flat=lambda i: not (st["long"] or st["short"])),
        _update=lambda bar: {**SIG, **signals},
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: 3.0,
        submit_order=lambda order: calls.append(("enter", order)),
        order_factory=SimpleNamespace(market=lambda instrument_id, order_side, quantity: (order_side, quantity)),
    )
    for name in ("_latch_exit", "_stop_hit", "_take_profit_hit", "_open", "_flatten", "_enter",
                 "on_position_closed"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _sbar(high, low, close):
    return SimpleNamespace(bar_type="BT", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_entry_records_source_atr_brackets():
    stub, calls, _ = _stub(enter_long=True)
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("enter", (OrderSide.BUY, 3.0))]
    assert stub._stop_price == pytest.approx(100.0 - 2.0 * stub.config.sl_multiplier)
    assert stub._take_profit_price == pytest.approx(100.0 + 2.0 * stub.config.tp_multiplier)


def test_atr_stop_breach_latches_reduce_only_exit_without_entry():
    stub, calls, st = _stub(long=True, stop=96.0, tp=110.0, enter_long=True)
    Cls.on_bar(stub, _sbar(101.0, 96.01, 97.0))
    assert calls == []
    Cls.on_bar(stub, _sbar(101.0, 96.0, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None and stub._stop_price == 0.0
    st.update(long=False, pending=True)
    Cls.on_bar(stub, _sbar(101.0, 96.0, 97.0))
    assert stub._exit_pending is True
    st["pending"] = False
    Cls.on_bar(stub, _sbar(101.0, 96.0, 97.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_position_without_bracket_levels_is_closed():
    stub, calls, _ = _stub(short=True, stop=0.0, tp=0.0)
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_reversal_closes_first_and_defers_the_new_side():
    stub, calls, st = _stub(long=True, stop=90.0, tp=110.0, enter_short=True)
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0, 2.0)
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert len(calls) == 1  # still long: nothing opens
    stub._deferred_entry = (OrderSide.SELL, 100.0, 2.0)
    st["long"] = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", (OrderSide.SELL, 3.0))


def test_take_profit_then_same_bar_entry_is_deferred():
    stub, calls, _ = _stub(long=True, stop=90.0, tp=105.0, enter_long=True)
    Cls.on_bar(stub, _sbar(105.0, 99.0, 104.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 104.0, 2.0)
