import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.donchian_vol_atr_trail_flip import (
    DonchianVolAtrTrailFlip,
    DonchianVolAtrTrailFlipConfig,
)


def _bar(close: float, high: float, low: float, volume: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DonchianVolAtrTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DonchianVolAtrTrailFlip(config)
        self.assertEqual(strategy.config.channel_length, 40)
        self.assertEqual(strategy.config.volume_threshold, 120.0)

    def test_advance_synthetic_bars(self):
        config = DonchianVolAtrTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DonchianVolAtrTrailFlip(config)
        price = 100.0
        result = None
        for i in range(50):
            price += 0.4 if i % 2 == 0 else -0.2
            result = strategy._advance(
                _bar(price, price + 1.5, price - 1.2, 150.0 + i, i + 1),
                trade=False,
            )
        self.assertIsNotNone(result)
        trailstop, up_bound, down_bound, has_vol = result
        self.assertGreater(trailstop, 0.0)
        self.assertGreaterEqual(up_bound, down_bound)
        self.assertIsInstance(has_vol, bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.donchian_vol_atr_trail_flip import strategy as strategy_module
from strategies.donchian_vol_atr_trail_flip.strategy import DonchianVolAtrTrailFlip as CLS
from strategies.donchian_vol_atr_trail_flip.strategy import DonchianVolAtrTrailFlipConfig as CFG

PACKAGE = _V3Path(__file__).resolve().parents[1]
BAR = _V3BarType.from_str("SOLUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
INSTRUMENT = str(BAR.instrument_id)


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return CFG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if '':
        assert definitions['']["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None, volume=1000.0):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, open=_num(open_), high=_num(high), low=_num(low),
                           close=_num(close), volume=_num(volume), ts_event=0)

def _vol_stub(*, flat=True, pending=False, long=False, short=False):
    calls = []
    state = {"flat": flat, "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_flat=lambda i: state["flat"],
                                  is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        _exit_pending=False, _armed_long=101.0, _armed_short=90.0,
        _has_pending=lambda: state["pending"],
        _advance=lambda bar, trade: None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_begin_exit", "_continue_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_v3_entry_only_when_flat_without_pending_or_latch():
    stub, calls, _ = _vol_stub(flat=False, short=True)
    CLS.on_bar(stub, _market_bar(102.0, 95.0, 101.5))
    assert calls == []
    stub2, calls2, _ = _vol_stub(pending=True)
    CLS.on_bar(stub2, _market_bar(102.0, 95.0, 101.5))
    assert calls2 == []
    stub3, calls3, _ = _vol_stub()
    CLS.on_bar(stub3, _market_bar(102.0, 95.0, 101.5))
    assert calls3 == [("enter", OrderSide.BUY, 101.5)] and stub3._just_opened == 1


def test_v3_rejected_sizing_does_not_mark_position_opened():
    stub, calls, _ = _vol_stub()
    stub._enter = lambda side, price: False
    CLS.on_bar(stub, _market_bar(102.0, 95.0, 101.5))
    assert not hasattr(stub, "_just_opened")


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _vol_stub(flat=False, long=True)
    stub._begin_exit()
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    CLS.on_bar(stub, _market_bar(102.0, 95.0, 101.5))
    assert calls[-1] == ("close", INSTRUMENT, True) and stub._exit_pending is True
    state.update(flat=True, long=False, pending=True)
    CLS.on_bar(stub, _market_bar(102.0, 95.0, 101.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._armed_long = 101.0
    CLS.on_bar(stub, _market_bar(102.0, 95.0, 101.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 101.5)


def test_v3_all_exit_branches_use_the_latch():
    source = (PACKAGE / "strategy.py").read_text()
    on_bar = source[source.index("    def on_bar("):source.index("    def _begin_exit(")]
    assert "close_all_positions" not in on_bar
    assert on_bar.count("self._begin_exit()") == 6


def test_v3_atr_stop_starts_from_actual_average_entry():
    config = _config()
    strategy = CLS(config)
    strategy._avg_px = lambda: 100.0
    strategy._refresh_stops(101.0, 6.0, is_long=True, is_short=False, just_opened=1)
    assert strategy._rbs == pytest.approx(94.0)
    strategy._refresh_stops(99.0, 6.0, is_long=False, is_short=True, just_opened=-1)
    assert strategy._rss == pytest.approx(106.0)


if __name__ == "__main__":
    unittest.main()
