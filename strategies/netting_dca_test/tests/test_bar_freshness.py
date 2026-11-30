"""已收盘 K 线的新鲜度按收盘时间计算，不连接账户。"""
import sys
import types
from types import SimpleNamespace as NS, MethodType

if 'nautilus_trader.trading.strategy' not in sys.modules:
    # This check does not need the native engine. Stub only the import surface.
    _stubs = {name: types.ModuleType(name) for name in (
        'nautilus_trader', 'nautilus_trader.model', 'nautilus_trader.model.enums',
        'nautilus_trader.trading', 'nautilus_trader.trading.strategy',
        'nautilus_trader.config', 'nautilus_trader.model.data',
        'nautilus_trader.model.identifiers', 'nautilus_trader.model.objects',
    )}

    class _ConfigBase:
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__()

    _stubs['nautilus_trader.model.objects'].Quantity = object
    _stubs['nautilus_trader.model.enums'].OrderSide = NS(BUY='BUY', SELL='SELL')
    _stubs['nautilus_trader.model.enums'].TimeInForce = NS(GTC='GTC')
    _stubs['nautilus_trader.trading.strategy'].Strategy = object
    _stubs['nautilus_trader.config'].StrategyConfig = _ConfigBase
    _stubs['nautilus_trader.config'].PositiveFloat = float
    _stubs['nautilus_trader.model.data'].BarType = str
    _stubs['nautilus_trader.model.identifiers'].ClientOrderId = str
    _stubs['nautilus_trader.model.identifiers'].InstrumentId = str
    sys.modules.update(_stubs)

from ..model import D, Rules, Settings, TestModel
from ..strategy import NettingTestExecution

MINUTE_NS = 60_000_000_000
OPEN_NS = 1_700_000_460_000_000_000


def execution(venue, now_ns, monkeypatch):
    from .. import strategy as strategy_module

    monkeypatch.setattr(strategy_module, 'account_exposure_snapshot',
                        lambda *args, **kwargs: NS(current_equity='10000'))
    plans, events = [], []
    ident = f'BTC-USDT-SWAP.{venue}'
    bar_type = f'{ident}-1-MINUTE-LAST-EXTERNAL'
    clock = NS(now=now_ns)
    clock.timestamp_ns = lambda: clock.now
    model = TestModel(Settings('dca', D('1000')), Rules(D('0.01'), D('0.001')),
                      lambda *args, **kwargs: None)
    # 显式绑定纯回调，避免原生 Actor 的只读 config/clock 与测试桩赋值冲突。
    owner = NS()
    for name in ('settle_terminals', 'cancel_timed_out', 'completed_bar_close_ns',
                 'warn_once', 'positions', 'actual_position', 'cancel_pending'):
        setattr(owner, name, MethodType(getattr(NettingTestExecution, name), owner))
    owner.config = NS(bar_type=bar_type, decision_interval_seconds=60, max_bar_age_seconds=60,
                      order_timeout_seconds=120)
    owner.instrument_id = ident
    owner.started = True
    owner.execution_uncertain = False
    owner.last_bar_ts = None
    owner.last_warning = {}
    owner.awaiting_terminal = {}
    owner.native_ids = {}
    owner.cancel_requested = set()
    owner.clock = clock
    owner.model = model
    owner.portfolio = object()
    owner.cache = NS(positions_open=lambda instrument_id=None: [], order=lambda client_id: None)
    owner.event = lambda event, **fields: events.append((event, fields))
    owner.submit_plan = lambda plan: plans.append(plan)
    return owner, plans, events


def candle(owner, ts_event, ts_init, close='100'):
    return NS(bar_type=owner.config.bar_type, ts_event=ts_event, ts_init=ts_init, close=close)


def paused(events):
    return [fields['reason'] for event, fields in events if event == 'strategy.paused']


def test_okx_just_closed_bar_is_aged_from_its_close(monkeypatch):
    # 17:11:00 开盘，17:12:00 收盘，17:12:01.024 到达。按开盘时间是 61.024 秒。
    arrive = OPEN_NS + MINUTE_NS + 1_024_000_000
    owner, plans, events = execution('OKX', arrive, monkeypatch)
    NettingTestExecution.on_bar(owner, candle(owner, OPEN_NS, arrive))
    assert len(plans) == 1
    assert paused(events) == []
    assert owner.last_bar_ts == OPEN_NS


def test_okx_bar_older_than_the_limit_after_close_is_rejected(monkeypatch):
    arrive = OPEN_NS + MINUTE_NS + 61 * 1_000_000_000
    owner, plans, events = execution('OKX', arrive, monkeypatch)
    NettingTestExecution.on_bar(owner, candle(owner, OPEN_NS, arrive))
    assert plans == []
    assert paused(events) == ['FRESH_COMPLETED_BAR_REQUIRED']
    assert owner.last_bar_ts is None


def test_okx_bar_still_inside_its_minute_is_rejected(monkeypatch):
    arrive = OPEN_NS + 30 * 1_000_000_000
    owner, plans, events = execution('OKX', arrive, monkeypatch)
    NettingTestExecution.on_bar(owner, candle(owner, OPEN_NS, arrive))
    assert plans == []
    assert paused(events) == ['FRESH_COMPLETED_BAR_REQUIRED']


def test_okx_duplicate_and_older_bars_do_not_make_another_decision(monkeypatch):
    arrive = OPEN_NS + MINUTE_NS + 1_024_000_000
    owner, plans, events = execution('OKX', arrive, monkeypatch)
    fresh = candle(owner, OPEN_NS, arrive)
    NettingTestExecution.on_bar(owner, fresh)
    NettingTestExecution.on_bar(owner, fresh)
    owner.clock.now += MINUTE_NS
    NettingTestExecution.on_bar(owner, candle(owner, OPEN_NS - MINUTE_NS, owner.clock.now))
    assert len(plans) == 1
    assert paused(events) == []


def test_okx_catalog_bar_already_stamped_at_the_close_is_accepted(monkeypatch):
    close = OPEN_NS + MINUTE_NS
    owner, plans, events = execution('OKX', close, monkeypatch)
    NettingTestExecution.on_bar(owner, candle(owner, close, close))
    assert len(plans) == 1
    assert paused(events) == []


def test_close_stamped_venues_keep_the_exchange_timestamp(monkeypatch):
    close = OPEN_NS + MINUTE_NS - 1_000_000
    arrive = OPEN_NS + MINUTE_NS + 1_024_000_000
    for venue in ('BINANCE', 'DYDX'):
        owner, plans, events = execution(venue, arrive, monkeypatch)
        NettingTestExecution.on_bar(owner, candle(owner, close, arrive))
        assert len(plans) == 1
        assert paused(events) == []
