import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_rsi_cci_dca_long import MtfRsiCciDcaLong, MtfRsiCciDcaLongConfig


def _bar(spec: str, close: float, i: int) -> Bar:
    bt = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{spec}")
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bt,
        open=px,
        high=px,
        low=px,
        close=px,
        volume=Quantity.from_str("1"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MtfRsiCciDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(MtfRsiCciDcaLong._weights(config), (0.1303, 0.1429, 0.1719, 0.2267, 0.328))

    def test_feed_and_buy_ok_path(self):
        strategy = MtfRsiCciDcaLong(
            MtfRsiCciDcaLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            )
        )
        price = 50000.0
        specs = (
            "5-MINUTE-LAST-EXTERNAL",
            "15-MINUTE-LAST-EXTERNAL",
            "30-MINUTE-LAST-EXTERNAL",
        )
        for i in range(25):
            for spec in specs:
                close = price - i * 100.0
                strategy._update_feed(_bar(spec, close, i))
        self.assertIsInstance(strategy._buy_ok(), bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.mtf_rsi_cci_dca_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.MtfRsiCciDcaLong
CfgCls = strategy_module.MtfRsiCciDcaLongConfig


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
    assert one == pytest.approx(100000.0 * 1.0 * 0.03909 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.03909 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "mtf-rsi-cci-dca-long"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.2}, {"order_weight_5": 1.0}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}])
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
    # Legacy account-balance notional_fraction 0.30 x first weight 0.1303 at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(3909.0)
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


def _layer_stub():
    stub = _sizing_stub()
    stub._weights = Cls._weights
    return stub


def test_layers_scale_by_source_weights(capsys):
    stub = _layer_stub()
    first = _size(stub, 0)
    _event(capsys)
    last = _size(stub, 4)
    _event(capsys)
    assert float(first) == pytest.approx(100000.0 * 0.3 * 0.1303 / 200.0, abs=0.01)
    assert float(last) == pytest.approx(100000.0 * 0.3 * 0.328 / 200.0, abs=0.01)


def test_last_allowed_layer_succeeds_and_next_layer_rejected(capsys):
    stub = _layer_stub()
    # Explicit hard cap isolates the boundary from the recommended preset.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    base = 100000.0 * 0.3
    weights = Cls._weights(stub.config)
    held = base * sum(weights[:4])
    assert _size(stub, 4, gross=held) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    # Any further layer (e.g. a repeated first-size layer) exceeds the measured envelope.
    assert _size(stub, 0, gross=held + base * weights[4] + 0.03 * 100000.0) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_same_bar_layers_count_previous_submissions(capsys):
    stub = _layer_stub()
    # Explicit hard cap isolates the boundary from the recommended preset.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    snapshot = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    prior = (("O-1", 20000.0),)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        assert Cls._qty(stub, 100.0, 4, prior) is not None
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0, exclude_order_ids=("O-1",))
    assert _event(capsys)["context"]["reserved_open_order_exposure"] == 20000.0
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        assert Cls._qty(stub, 100.0, 4, (("O-1", 20000.0), ("O-2", 7000.0))) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _bar_stub(*, long=False, pending=False, buy_ok=True, avg_px_open=100.0, positions=None,
              anchor=0.0, filled=0):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if long else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        _bar_types=(), _exit_pending=False, _anchor_price=anchor, _filled_levels=filled,
        _weights=Cls._weights,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _buy_ok=lambda: buy_ok,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _add_level=lambda level, price, submitted=None: calls.append(("add", level, price)),
    )
    for name in ("_latch_exit", "_average_entry"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _stub_bar(low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: max(low, close)),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_consensus_opens_first_layer_and_gap_adds_several():
    stub, calls, state = _bar_stub()
    Cls.on_bar(stub, _stub_bar(99.0, 100.0))
    assert calls == [("add", 0, 100.0)] and stub._anchor_price == 100.0
    state.update(long=True, positions=[SimpleNamespace(avg_px_open=100.0)])
    Cls.on_bar(stub, _stub_bar(59.0, 59.0))
    assert calls[1:] == [("add", 1, 59.0), ("add", 2, 59.0)] and stub._filled_levels == 3


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0, anchor=150.0, filled=5)
    Cls.on_bar(stub, _stub_bar(30.01, 31.0))
    assert calls == []
    Cls.on_bar(stub, _stub_bar(30.0, 31.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._filled_levels == 0
    state.update(long=False, positions=[], pending=True)
    Cls.on_bar(stub, _stub_bar(31.0, 31.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "add"]
    state["pending"] = False
    Cls.on_bar(stub, _stub_bar(31.0, 31.0))
    assert stub._exit_pending is False and calls[-1] == ("add", 0, 31.0)


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, anchor=100.0, filled=1)
    Cls.on_bar(stub, _stub_bar(100.0, 101.39))
    assert calls == []
    Cls.on_bar(stub, _stub_bar(100.0, 101.4))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_stop_from_average_entry_without_ladder_state():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, anchor=0.0, filled=0)
    Cls.on_bar(stub, _stub_bar(31.0, 40.0))
    assert calls == []  # no ladder anchor: no adds, stop still active
    Cls.on_bar(stub, _stub_bar(30.0, 40.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, positions=[])
    Cls.on_bar(stub, _stub_bar(99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
