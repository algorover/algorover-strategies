"""Maker-only range reacceptance portfolio with shared-NAV risk controls."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta
from math import ceil, exp, isfinite, log, sqrt
from statistics import median

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, OrderSizingErrorCode, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ar-mb-rank-reconvergence-basket"
# Venues that cap a reduce-only order at the open position (Lighter testnet, 2026-11-11):
# a residual below the minimum is sent at the minimum and only the residual fills.
OVERSIZE_REDUCE_ONLY_VENUES = frozenset({"LIGHTER"})
# Headroom so a minimum-notional exit sized at one price still clears it after a small move.
OVERSIZE_NOTIONAL_HEADROOM = 1.05


def plan_exit_quantity(*, quantity, price, venue, size_increment, multiplier=1.0, min_quantity=None, min_notional=None):
    """Reduce-only exit size for an actual position: ``(quantity, None)`` or ``(None, error)``.

    The same minimum checks the Nautilus RiskEngine applies decide whether the residual can
    be sent. Below them, capped venues get an oversized order; elsewhere the residual is
    unclosable and resending it would only be denied again.
    """
    try:
        validate_order_minimums(quantity=quantity, price=price, contract_multiplier=multiplier,
                                min_quantity=min_quantity, min_notional=min_notional)
        return quantity, None
    except OrderSizingError as error:
        if error.code != OrderSizingErrorCode.BELOW_MINIMUM or venue not in OVERSIZE_REDUCE_ONLY_VENUES:
            return None, error
    floor = max(quantity, min_quantity or 0.0,
                (min_notional or 0.0)*OVERSIZE_NOTIONAL_HEADROOM/(price*multiplier))
    return ceil(floor/size_increment-1e-9)*size_increment, None


class RankReconvergenceBasketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    rotation_mode: bool = False
    maker_only: bool = True
    screen_family: str = ""
    screen_fast: PositiveInt = 10
    screen_slow: PositiveInt = 21
    screen_extreme: PositiveFloat = 60
    screen_recovery: PositiveFloat = 20
    screen_rank_window: PositiveInt = 100
    screen_episode_ttl: PositiveInt = 60
    screen_stop_atr: PositiveFloat = 1
    screen_target_atr: PositiveFloat = 1.5
    screen_bb_multiplier: PositiveFloat = 2
    screen_kc_multiplier: PositiveFloat = 1.5
    screen_min_squeeze_bars: PositiveInt = 2
    coil_breakout_mode: bool = False
    coil_inside_reversion: bool = False
    coil_box_bars: PositiveInt = 3
    coil_narrow_lookback: PositiveInt = 7
    coil_volume_ratio: PositiveFloat = 1.3
    coil_max_width_atr: PositiveFloat = .75
    coil_target_width: PositiveFloat = 2
    coil_ttl_minutes: PositiveInt = 5
    pressure_pullback_mode: bool = False
    pressure_lookback: PositiveInt = 60
    pressure_threshold: PositiveFloat = .2
    pressure_min_pullback_atr: PositiveFloat = .25
    pressure_failed_reclaim: bool = False
    pressure_divergence_mode: bool = False
    pressure_relative_filter: bool = False
    cross_impact_mode: bool = False
    leader_pullback_mode: bool = False
    ratio_reversal_mode: bool = False
    ratio_lookback: PositiveInt = 60
    ratio_entry_z: PositiveFloat = 1.8
    ratio_rearm_z: PositiveFloat = .5
    ratio_recovery_fraction: PositiveFloat = .2
    ratio_min_gap_bps: PositiveFloat = 8
    ratio_max_drift_scale: PositiveFloat = 1
    passive_ratio_exit: bool = False
    ratio_allow_short: bool = True
    ratio_pair_mode: bool = False
    ratio_sequential_entry: bool = False
    ratio_stop_scale: PositiveFloat = 2
    ratio_complete_taker: bool = False
    completion_taker_fee_bps: PositiveFloat = 2
    completion_fee_multiplier: PositiveFloat = 2
    ratio_min_prior_traversals: int = 0
    slow_horizon: PositiveInt = 240
    leader_pullback_atr: PositiveFloat = .5
    leader_trail_atr: PositiveFloat = 2
    leader_min_strength: PositiveFloat = .5
    leader_volatility_stride: PositiveInt = 1
    leader_slow_atr_length: PositiveInt = 14
    leader_short_mode: bool = False
    auction_failure_mode: bool = False
    auction_followthrough: bool = False
    auction_range_invalidation: bool = False
    auction_quiet_reacceptance: bool = False
    auction_target_opposite_edge: bool = False
    auction_quote_range_edge: bool = False
    passive_auction_exit: bool = False
    auction_require_trend_exhaustion: bool = False
    auction_context_follow_trend: bool = False
    auction_context_min_bps: float = 0.0
    auction_context_max_bps: PositiveFloat = 1000000.0
    auction_context_minutes: PositiveInt = 240
    auction_rebreak_continuation: bool = False
    auction_rebreak_range_projection: bool = False
    auction_range_lookback: PositiveInt = 30
    auction_efficiency_lookback: PositiveInt = 60
    auction_volume_lookback: PositiveInt = 60
    auction_max_efficiency: PositiveFloat = .3
    auction_min_efficiency: float = 0.0
    auction_high_volume_ratio: PositiveFloat = 1.5
    auction_return_volume_ratio: PositiveFloat = .7
    auction_stop_buffer_atr: float = .25
    auction_min_reward_risk: PositiveFloat = 1.25
    auction_ttl_minutes: PositiveInt = 5
    auction_allow_long: bool = True
    auction_allow_short: bool = True
    auction_long_instrument_ids: tuple[str, ...] = ()
    auction_short_instrument_ids: tuple[str, ...] = ()
    auction_tick_entry: bool = False
    forecast_horizon: PositiveInt = 15
    forecast_lookback: PositiveInt = 240
    forecast_min_observations: PositiveInt = 90
    min_forecast_bps: PositiveFloat = 8
    min_forecast_correlation: PositiveFloat = .15
    forecast_rank_threshold: PositiveFloat = .9
    calibrate_forecasts: bool = False
    calibration_min_observations: PositiveInt = 60
    use_rank_thrust_setup: bool = False
    fade_rank_thrust: bool = False
    thrust_min_pullback_fraction: PositiveFloat = .2
    thrust_max_pullback_fraction: PositiveFloat = .65
    use_structure_bracket: bool = False
    min_structure_reward_bps: PositiveFloat = 8
    min_structure_risk_bps: PositiveFloat = 3
    trend_horizon: PositiveInt = 60
    min_trend_bps: PositiveFloat = 15
    pullback_rank: PositiveFloat = .1
    recovery_atr: PositiveFloat = .25
    min_recovery_bps: PositiveFloat = 5
    atr_length: PositiveInt = 30
    stop_atr: PositiveFloat = 3
    take_profit_atr: PositiveFloat = 5
    min_stop_bps: PositiveFloat = 15
    return_horizon: PositiveInt = 3
    rank_lookback: PositiveInt = 90
    entry_rank_gap: PositiveFloat = .6
    exit_rank_gap: PositiveFloat = .1
    rearm_rank_gap: PositiveFloat = .25
    min_return_correlation: float = .4
    use_price_reconvergence: bool = False
    use_frozen_hedge_ratio: bool = False
    use_hedged_return_rank: bool = False
    require_mean_reverting_spread: bool = False
    price_lookback: PositiveInt = 90
    entry_price_rank: PositiveFloat = .8
    min_reversion_bps: PositiveFloat = 20
    confirm_price_recovery: bool = False
    recovery_fraction: PositiveFloat = .25
    recovery_rank_gap: float = .2
    setup_ttl_minutes: PositiveInt = 10
    entry_offset_bps: PositiveFloat = .1
    entry_ttl_minutes: PositiveInt = 2
    max_hold_minutes: PositiveInt = 45
    pair_stop_bps: PositiveFloat = 30
    leg_stop_pct: PositiveFloat = 1
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000
    leverage: PositiveFloat = 1
    order_fraction: PositiveFloat = .3
    max_equivalent_leverage: PositiveFloat = 1
    max_total_exposure_fraction: PositiveFloat = 1


@dataclass
class AssetState:
    instrument_id: InstrumentId
    bar_type: BarType
    instrument: object = None
    last_ts: int = 0
    last_live_ts: int = 0
    mark: float = 0
    closes: deque = field(default_factory=lambda: deque(maxlen=1024))
    returns: deque = field(default_factory=lambda: deque(maxlen=1024))
    prior_returns: tuple = ()
    rank: float = .5
    ready: bool = False
    target_qty: float = 0
    side: object = None
    previous_rank: float = .5
    atr: float = 0
    trend_return: float = 0
    setup_side: int = 0
    setup_started: int = 0
    setup_extreme: float = 0
    entry_atr: float = 0
    setup_impulse: float = 0
    setup_origin: float = 0
    signal_target: float = 0
    signal_stop: float = 0
    entry_target: float = 0
    entry_stop: float = 0
    entry_range_low: float = 0
    entry_range_high: float = 0
    forecast: float = 0
    forecast_valid: bool = False
    forecast_correlation: float = 0
    forecast_armed: bool = True
    forecast_sign: int = 0
    forecasts: deque = field(default_factory=lambda: deque(maxlen=1024))
    prior_atr: float = 0
    bar_low: float = 0
    previous_close: float = 0
    leader_eligible: bool = False
    leader_slow_return: float = 0
    leader_armed: bool = True
    favorable_close: float = 0
    leader_score: float = 0
    signal_reversal_score: float = 0
    slow_context: object = None
    signal_atr: float = 0
    signal_context_ts: int = 0
    bar_high: float = 0
    previous_low: float = 0
    highs: deque = field(default_factory=lambda:deque(maxlen=512))
    lows: deque = field(default_factory=lambda:deque(maxlen=512))
    volumes: deque = field(default_factory=lambda:deque(maxlen=512))
    bar_volume: float = 0
    auction: object = None
    pressure_episode: object = None
    pressure_relative_return: float = 0
    coil: object = None
    screen: object = None
    screen_episode: object = None


class WilderRelativeStrength:
    """Small independent Wilder-average RSI, used on both price and signed streak."""
    def __init__(self,length):
        self.length=length;self.previous=None;self.count=0
        self.gain=self.loss=0.0;self.value=None

    def observe(self,value):
        if self.previous is None:
            self.previous=value
            return None
        delta=value-self.previous;self.previous=value;self.count+=1
        gain,loss=max(delta,0),max(-delta,0)
        if self.count<=self.length:
            self.gain+=gain/self.length;self.loss+=loss/self.length
        else:
            self.gain+=(gain-self.gain)/self.length;self.loss+=(loss-self.loss)/self.length
        if self.count>=self.length:
            self.value=50.0 if self.gain+self.loss==0 else 100*self.gain/(self.gain+self.loss)
        return self.value


def linear_regression_endpoint(values):
    """Endpoint of a least-squares line through available observations only."""
    n=len(values)
    if n<2:return values[-1] if n else 0.0
    center=(n-1)/2;mean=sum(values)/n
    denominator=sum((i-center)**2 for i in range(n))
    slope=sum((i-center)*(v-mean) for i,v in enumerate(values))/denominator
    return mean+slope*center


class PublicIndicatorState:
    """Independent mathematical implementation, not imported/copied Pine signal code."""
    def __init__(self,config):
        self.config=config;self.count=0;self.last_ts=0
        self.current=self.previous=self.signal=self.previous_signal=0.0
        self.basis=self.deviation=self.wave=0.0
        self.waves=deque(maxlen=4)
        self.ready=False
        self.price_rsi=WilderRelativeStrength(config.screen_fast)
        self.streak_rsi=WilderRelativeStrength(config.screen_slow)
        self.last_close=None;self.streak=0;self.percentile=None
        self.rocs=deque(maxlen=getattr(config,"screen_rank_window",100))
        self.closes=deque(maxlen=256);self.highs=deque(maxlen=256);self.lows=deque(maxlen=256);self.trs=deque(maxlen=256);self.deviations=deque(maxlen=256)
        self.in_squeeze=False;self.squeeze_count=self.previous_squeeze_count=0

    def observe(self,timestamp,high,low,close):
        if timestamp<=self.last_ts:
            return
        self.last_ts=timestamp;self.count+=1
        self.previous,self.previous_signal=self.current,self.signal
        if getattr(self.config,"screen_family","")=="squeeze":
            tr=max(high-low,abs(high-self.last_close),abs(low-self.last_close)) if self.last_close is not None else high-low
            self.last_close=close
            self.closes.append(close);self.highs.append(high);self.lows.append(low);self.trs.append(tr)
            n=self.config.screen_fast
            if len(self.closes)<n:return
            closes=list(self.closes)[-n:];highs=list(self.highs)[-n:];lows=list(self.lows)[-n:]
            mean=sum(closes)/n;deviation=sqrt(sum((p-mean)**2 for p in closes)/n)
            true_range=sum(list(self.trs)[-n:])/n
            self.previous_squeeze_count=self.squeeze_count
            self.in_squeeze=self.config.screen_bb_multiplier*deviation<self.config.screen_kc_multiplier*true_range
            self.squeeze_count=self.squeeze_count+1 if self.in_squeeze else 0
            middle=((max(highs)+min(lows))/2+mean)/2
            self.deviations.append(close-middle)
            if len(self.deviations)>=self.config.screen_slow:
                self.current=linear_regression_endpoint(list(self.deviations)[-self.config.screen_slow:])
                self.signal=self.previous;self.ready=True
            return
        if getattr(self.config,"screen_family","wavetrend")=="connors":
            if self.last_close is not None:
                self.streak=(self.streak+1 if self.streak>0 else 1) if close>self.last_close else (self.streak-1 if self.streak<0 else -1) if close<self.last_close else 0
                roc=100*(close/self.last_close-1)
                # The current ROC is compared to PRIOR observations, then appended.
                self.percentile=100*sum(v<roc for v in self.rocs)/len(self.rocs) if len(self.rocs)==self.rocs.maxlen else None
                self.rocs.append(roc)
            self.last_close=close
            price_rsi=self.price_rsi.observe(close);streak_rsi=self.streak_rsi.observe(self.streak)
            self.ready=price_rsi is not None and streak_rsi is not None and self.percentile is not None
            if self.ready:self.current=(price_rsi+streak_rsi+self.percentile)/3
            self.signal=self.current
            return
        price=(high+low+close)/3
        if self.count==1:self.basis=price
        alpha=2/(self.config.screen_fast+1)
        self.basis+=alpha*(price-self.basis)
        self.deviation+=alpha*(abs(price-self.basis)-self.deviation)
        normalized=(price-self.basis)/(.015*self.deviation) if self.deviation>1e-12 else 0
        self.wave+=2/(self.config.screen_slow+1)*(normalized-self.wave)
        self.waves.append(self.wave)
        self.current=self.wave;self.signal=sum(self.waves)/len(self.waves)
        self.ready=self.count>=3*max(self.config.screen_fast,self.config.screen_slow)


@dataclass
class PublicIndicatorEpisode:
    armed: bool = True
    active: bool = False
    direction: int = 0
    started: int = 0
    atr: float = 0
    context_ts: int = 0


def public_indicator_signal(state,config,timestamp):
    b=state.screen
    if b is None or not b.ready:
        return None
    if state.screen_episode is None:state.screen_episode=PublicIndicatorEpisode()
    e=state.screen_episode
    if config.screen_family=="squeeze":
        if e.active:
            if timestamp<=e.started:return None
            if timestamp-e.started>config.screen_episode_ttl*60_000_000_000:
                e.active=False;e.armed=False
                return None
            if not b.in_squeeze:
                e.active=False;e.armed=False
                direction=1 if b.current>0 else -1 if b.current<0 else 0
                if b.previous_squeeze_count>=config.screen_min_squeeze_bars and direction and direction*(b.current-b.previous)>0 and direction*(state.mark-state.previous_close)>0:
                    e.direction=direction
                    state.signal_target=state.mark+direction*config.screen_target_atr*e.atr
                    state.signal_stop=state.mark-direction*config.screen_stop_atr*e.atr
                    state.signal_atr,state.signal_context_ts=e.atr,e.context_ts
                    return direction,abs(b.current)/e.atr
            return None
        if not b.in_squeeze:e.armed=True
        atr=leader_volatility(state,config,timestamp)
        if e.armed and b.in_squeeze and atr>0:
            e.armed,e.active=False,True;e.started=timestamp;e.atr=atr
            e.context_ts=state.slow_context.completed_ts if state.slow_context is not None else timestamp-60_000_000_000
        return None
    if e.active:
        if timestamp<=e.started:return None
        if timestamp-e.started>config.screen_episode_ttl*60_000_000_000:
            e.active=False;e.armed=False
            return None
        if config.screen_family=="connors":
            crossed=(b.previous<config.screen_recovery<=b.current) if e.direction>0 else (b.previous>100-config.screen_recovery>=b.current)
        else:
            crossed=(b.current>b.signal and b.previous<=b.previous_signal and b.current<0) if e.direction>0 else (b.current<b.signal and b.previous>=b.previous_signal and b.current>0)
        if crossed and e.direction*(state.mark-state.previous_close)>0:
            e.active=False;e.armed=False
            state.signal_target=state.mark+e.direction*config.screen_target_atr*e.atr
            state.signal_stop=state.mark-e.direction*config.screen_stop_atr*e.atr
            state.signal_atr,state.signal_context_ts=e.atr,e.context_ts
            strength=abs(b.current-b.previous)/100 if config.screen_family=="connors" else abs(b.current-b.signal)/max(config.screen_extreme,1)
            return e.direction,strength
        return None
    if config.screen_family=="connors":
        if 40<=b.current<=60:e.armed=True
        direction=1 if b.current<config.screen_extreme else -1 if b.current>100-config.screen_extreme else 0
    else:
        if abs(b.current)<config.screen_extreme/3:e.armed=True
        direction=1 if b.current<-config.screen_extreme else -1 if b.current>config.screen_extreme else 0
    atr=leader_volatility(state,config,timestamp)
    if e.armed and direction and atr>0:
        e.armed,e.active=False,True;e.direction,e.started=direction,timestamp
        e.atr=atr;e.context_ts=state.slow_context.completed_ts if state.slow_context is not None else timestamp-60_000_000_000
    return None


@dataclass
class CoilBreakout:
    active: bool = False
    started: int = 0
    finished: int = 0
    high: float = 0
    low: float = 0
    atr: float = 0
    context_ts: int = 0
    volume_reference: float = 0
    direction: int = 0


def coil_breakout_signal(state,config,timestamp):
    """Prior narrow range plus inside bar arms; only a later actual break can trade."""
    if state.coil is None:
        state.coil=CoilBreakout()
    e=state.coil
    if e.active:
        if timestamp<=e.started:
            return None
        if timestamp-e.started>config.coil_ttl_minutes*60_000_000_000:
            e.active=False;e.finished=timestamp
            return None
        if getattr(config,"coil_inside_reversion",False):
            if not e.low<state.mark<e.high:
                e.active=False;e.finished=timestamp
                return None
            recovery=e.low+.25*(e.high-e.low) if e.direction>0 else e.high-.25*(e.high-e.low)
            if e.direction*(state.mark-recovery)>=0 and e.direction*(state.previous_close-recovery)<0:
                e.active=False;e.finished=timestamp
                if 0<state.bar_volume<=e.volume_reference:
                    target=e.high if e.direction>0 else e.low
                    stop=e.low if e.direction>0 else e.high
                    state.signal_target,state.signal_stop=target,stop
                    state.signal_atr,state.signal_context_ts=e.atr,e.context_ts
                    risk=e.direction*(state.mark-stop)
                    if risk>0:
                        return e.direction,e.direction*(target-state.mark)/risk
            return None
        direction=1 if state.mark>e.high else -1 if state.mark<e.low else 0
        if direction:
            e.active=False;e.finished=timestamp
            location=(2*state.mark-state.bar_high-state.bar_low)/(state.bar_high-state.bar_low) if state.bar_high>state.bar_low else 0
            target=(e.high if direction>0 else e.low)+direction*config.coil_target_width*(e.high-e.low)
            stop=e.low if direction>0 else e.high
            risk=direction*(state.mark-stop)
            if state.bar_volume>=config.coil_volume_ratio*e.volume_reference and direction*location>=.5 and direction*(target-state.mark)>0 and risk>0:
                state.signal_target,state.signal_stop=target,stop
                state.signal_atr,state.signal_context_ts=e.atr,e.context_ts
                return direction,direction*(target-state.mark)/risk*state.bar_volume/e.volume_reference
        return None
    n,k=config.coil_box_bars,config.coil_narrow_lookback
    if e.finished and timestamp-e.finished<=n*60_000_000_000:
        return None  # A new setup must use a completely fresh observed box.
    highs=list(state.highs)[:-1];lows=list(state.lows)[:-1];volumes=list(state.volumes)[:-1]
    if min(len(highs),len(lows))<n+k-1 or len(volumes)<30:
        return None
    widths=[max(highs[len(highs)-n-i:len(highs)-i])-min(lows[len(lows)-n-i:len(lows)-i]) for i in range(k)]
    high,low=max(highs[-n:]),min(lows[-n:])
    atr=leader_volatility(state,config,timestamp)
    reference=median(volumes[-30:])
    if 0<widths[0]<=min(widths) and atr>0 and widths[0]<=config.coil_max_width_atr*atr and state.bar_high<=high and state.bar_low>=low and reference>0:
        direction=1 if state.mark<=low+.2*(high-low) else -1 if state.mark>=high-.2*(high-low) else 0
        if getattr(config,"coil_inside_reversion",False) and (not direction or state.bar_volume>reference):
            return None
        e.active,e.started=True,timestamp
        e.high,e.low,e.atr,e.volume_reference=high,low,atr,reference
        e.direction=direction
        e.context_ts=state.slow_context.completed_ts if state.slow_context is not None else timestamp-60_000_000_000
    return None


@dataclass
class PressurePullback:
    armed: bool = True
    active: bool = False
    direction: int = 0
    started: int = 0
    mean: float = 0
    high: float = 0
    low: float = 0
    extreme: float = 0
    atr: float = 0
    pressure: float = 0
    context_ts: int = 0
    reclaimed_ts: int = 0
    reclaim_extreme: float = 0
    relative_return: float = 0


def update_prior_relative_returns(states,horizon):
    """Both current synchronized observations are excluded from relative context."""
    histories=[list(s.closes)[:-1] for s in states]
    if len(states)!=2 or any(len(h)<horizon+1 or min(h[-1],h[-horizon-1])<=0 for h in histories):
        for s in states:s.pressure_relative_return=0
        return
    returns=[log(h[-1]/h[-horizon-1]) for h in histories]
    states[0].pressure_relative_return=returns[0]-returns[1]
    states[1].pressure_relative_return=returns[1]-returns[0]


def pressure_pullback_signal(state,config,timestamp):
    """OHLC close-location volume is a proxy, never claimed as trade-side orderflow."""
    if state.pressure_episode is None:
        state.pressure_episode=PressurePullback()
    e=state.pressure_episode;n=config.pressure_lookback
    closes=list(state.closes)[:-1];highs=list(state.highs)[:-1];lows=list(state.lows)[:-1];volumes=list(state.volumes)[:-1]
    if min(len(closes)-1,len(highs),len(lows),len(volumes))<n:
        return None
    hs,ls,cs,vs=highs[-n:],lows[-n:],closes[-n:],volumes[-n:]
    total=sum(vs)
    if total<=0:
        return None
    pressure=sum(v*(2*c-h-l)/(h-l) for h,l,c,v in zip(hs,ls,cs,vs) if h>l)/total
    mean=sum(v*(h+l+c)/3 for h,l,c,v in zip(hs,ls,cs,vs))/total
    if getattr(config,"pressure_divergence_mode",False):
        if e.active:
            if timestamp<=e.started:
                return None
            e.extreme=min(e.extreme,state.bar_low) if e.direction>0 else max(e.extreme,state.bar_high)
            target=e.high if e.direction>0 else e.low
            if timestamp-e.started>config.setup_ttl_minutes*60_000_000_000 or e.direction*(target-state.mark)<=0:
                e.active=False
                return None
            crossed=e.direction*(state.mark-e.mean)>0 and e.direction*(state.previous_close-e.mean)<=0
            location=(2*state.mark-state.bar_high-state.bar_low)/(state.bar_high-state.bar_low) if state.bar_high>state.bar_low else 0
            if crossed:
                e.active=False
                risk=e.direction*(state.mark-e.extreme)
                if e.direction*location>0 and risk>0:
                    state.signal_target,state.signal_stop=target,e.extreme
                    state.signal_atr,state.signal_context_ts=e.atr,e.context_ts
                    return e.direction,abs(e.pressure)*e.direction*(target-state.mark)/risk
            return None
        if not e.armed and ((e.direction>0 and state.mark>=e.high) or (e.direction<0 and state.mark<=e.low) or pressure*e.direction<0):
            e.armed=True
        direction=1 if pressure>=config.pressure_threshold and closes[-1]<closes[-n-1] else -1 if pressure<=-config.pressure_threshold and closes[-1]>closes[-n-1] else 0
        atr=leader_volatility(state,config,timestamp)
        relative_ok=not getattr(config,"pressure_relative_filter",False) or direction*state.pressure_relative_return>0
        if e.armed and direction and relative_ok and atr>0 and direction*(state.mark-mean)<0:
            e.armed,e.active=False,True
            e.direction,e.started=direction,timestamp
            e.mean,e.high,e.low,e.atr,e.pressure=mean,max(hs),min(ls),atr,pressure
            e.extreme=state.bar_low if direction>0 else state.bar_high
            e.relative_return=state.pressure_relative_return
            e.context_ts=state.slow_context.completed_ts if state.slow_context is not None else timestamp-60_000_000_000
        return None
    if e.active:
        if timestamp<=e.started:
            return None
        if e.reclaimed_ts:
            direction=-e.direction
            target=e.low if direction<0 else e.high
            e.reclaim_extreme=max(e.reclaim_extreme,state.bar_high) if direction<0 else min(e.reclaim_extreme,state.bar_low)
            if timestamp-e.started>config.setup_ttl_minutes*60_000_000_000 or direction*(target-state.mark)<=0 or e.direction*((e.high if e.direction>0 else e.low)-state.mark)<=0:
                e.active=False
                return None
            crossed=e.direction*(state.mark-e.mean)<0 and e.direction*(state.previous_close-e.mean)>=0
            location=(2*state.mark-state.bar_high-state.bar_low)/(state.bar_high-state.bar_low) if state.bar_high>state.bar_low else 0
            if timestamp>e.reclaimed_ts and crossed:
                e.active=False
                risk=direction*(state.mark-e.reclaim_extreme)
                if direction*location>0 and risk>0:
                    state.signal_target,state.signal_stop=target,e.reclaim_extreme
                    state.signal_atr,state.signal_context_ts=e.atr,e.context_ts
                    return direction,abs(e.pressure)*direction*(target-state.mark)/risk
            return None
        e.extreme=min(e.extreme,state.bar_low) if e.direction>0 else max(e.extreme,state.bar_high)
        target=e.high if e.direction>0 else e.low
        if timestamp-e.started>config.setup_ttl_minutes*60_000_000_000 or e.direction*(target-state.mark)<=0:
            e.active=False
            return None
        crossed=e.direction*(state.mark-e.mean)>0 and e.direction*(state.previous_close-e.mean)<=0
        location=(2*state.mark-state.bar_high-state.bar_low)/(state.bar_high-state.bar_low) if state.bar_high>state.bar_low else 0
        if crossed:
            e.active=False
            if e.direction*location>0 and e.direction*(e.mean-e.extreme)>=config.pressure_min_pullback_atr*e.atr:
                if getattr(config,"pressure_failed_reclaim",False):
                    e.active=True
                    e.reclaimed_ts=timestamp
                    e.reclaim_extreme=state.bar_high if e.direction>0 else state.bar_low
                    return None
                state.signal_target,state.signal_stop=target,e.extreme
                state.signal_atr,state.signal_context_ts=e.atr,e.context_ts
                risk=e.direction*(state.mark-e.extreme)
                if risk>0:
                    return e.direction,abs(e.pressure)*e.direction*(target-state.mark)/risk
        return None
    if not e.armed and ((e.direction>0 and state.mark>=e.high) or (e.direction<0 and state.mark<=e.low) or pressure*e.direction<0):
        e.armed=True
    direction=1 if pressure>=config.pressure_threshold and closes[-1]>closes[-n-1] else -1 if pressure<=-config.pressure_threshold and closes[-1]<closes[-n-1] else 0
    atr=leader_volatility(state,config,timestamp)
    if e.armed and direction and atr>0 and direction*(state.previous_close-mean)>=0 and direction*(state.mark-mean)<0:
        e.armed,e.active=False,True
        e.direction,e.started=direction,timestamp
        e.reclaimed_ts,e.reclaim_extreme=0,0
        e.mean,e.high,e.low,e.atr,e.pressure=mean,max(hs),min(ls),atr,pressure
        e.extreme=state.bar_low if direction>0 else state.bar_high
        e.context_ts=state.slow_context.completed_ts if state.slow_context is not None else timestamp-60_000_000_000
    return None


@dataclass
class RangeAcceptance:
    armed: bool = True
    active: bool = False
    direction: int = 0
    started: int = 0
    low: float = 0
    high: float = 0
    atr: float = 0
    context_ts: int = 0
    volume_reference: float = 0
    excursion_volume: float = 0
    extreme: float = 0
    efficiency: float = 0
    accepted_ts: int = 0
    accepted_close: float = 0
    prior_context_return: float = 0
    accepted_extreme: float = 0
    accepted_volume: float = 0


def failed_auction_signal(state,config,timestamp):
    """A CLOSE excursion and later lower-volume CLOSE reacceptance are distinct events."""
    if state.auction is None:
        state.auction=RangeAcceptance()
    episode=state.auction
    n,e,v=config.auction_range_lookback,config.auction_efficiency_lookback,config.auction_volume_lookback
    closes=list(state.closes)[:-1];highs=list(state.highs)[:-1];lows=list(state.lows)[:-1];volumes=list(state.volumes)[:-1]
    if len(closes)<e+1 or len(highs)<n or len(volumes)<v:
        return None
    prior_low,prior_high=min(lows[-n:]),max(highs[-n:])
    if prior_high<=prior_low:
        return None
    if not episode.active and not episode.armed and prior_low+.25*(prior_high-prior_low)<=state.mark<=prior_high-.25*(prior_high-prior_low):
        episode.armed=True
    if episode.active:
        if timestamp<=episode.started:
            return None
        if not episode.accepted_ts:
            episode.extreme=min(episode.extreme,state.bar_low) if episode.direction>0 else max(episode.extreme,state.bar_high)
        target=(episode.high if episode.direction>0 else episode.low) if getattr(config,"auction_target_opposite_edge",False) else (episode.low+episode.high)/2
        if timestamp-episode.started>config.auction_ttl_minutes*60_000_000_000 or episode.direction*(target-state.mark)<=0:
            episode.active=False
            return None
        inside=episode.low<state.mark<episode.high
        if episode.accepted_ts:
            if getattr(config,"auction_rebreak_continuation",False):
                direction=-episode.direction
                episode.accepted_extreme=min(episode.accepted_extreme,state.bar_low) if direction>0 else max(episode.accepted_extreme,state.bar_high)
                boundary=episode.high if direction>0 else episode.low
                continuation_target=boundary+direction*(episode.high-episode.low) if getattr(config,"auction_rebreak_range_projection",False) else episode.extreme
                if direction*(state.mark-boundary)>0:
                    episode.active=False
                    if timestamp>episode.accepted_ts and state.bar_volume>=episode.accepted_volume and direction*(continuation_target-state.mark)>0:
                        state.signal_target=continuation_target
                        state.signal_stop=episode.accepted_extreme
                        state.signal_atr,state.signal_context_ts=episode.atr,episode.context_ts
                        risk=direction*(state.mark-state.signal_stop)
                        if risk>0:
                            return direction,direction*(state.signal_target-state.mark)/risk
                elif not inside:
                    episode.active=False
                return None
            if not inside:
                episode.active=False
                return None
            if timestamp>episode.accepted_ts and episode.direction*(state.mark-episode.accepted_close)>0:
                episode.active=False
                state.signal_target=target
                state.signal_stop=episode.extreme-episode.direction*config.auction_stop_buffer_atr*episode.atr
                state.signal_atr,state.signal_context_ts=episode.atr,episode.context_ts
                reward=episode.direction*(target-state.mark)
                risk=episode.direction*(state.mark-state.signal_stop)
                if risk>0:
                    return episode.direction,reward/risk
            return None
        if inside:
            episode.active=False
            crossed=state.previous_close<=episode.low if episode.direction>0 else state.previous_close>=episode.high
            if crossed and 0<state.bar_volume<=config.auction_return_volume_ratio*episode.excursion_volume and (not getattr(config,"auction_quiet_reacceptance",False) or state.bar_volume<=episode.volume_reference):
                episode.accepted_volume=state.bar_volume
                if getattr(config,"auction_followthrough",False) or getattr(config,"auction_rebreak_continuation",False):
                    episode.active=True
                    episode.accepted_ts,episode.accepted_close=timestamp,state.mark
                    episode.accepted_extreme=state.bar_low if episode.direction<0 else state.bar_high
                    episode.accepted_volume=state.bar_volume
                    return None
                state.signal_target=target
                state.signal_stop=episode.extreme-episode.direction*config.auction_stop_buffer_atr*episode.atr
                state.signal_atr,state.signal_context_ts=episode.atr,episode.context_ts
                reward=episode.direction*(target-state.mark)
                risk=episode.direction*(state.mark-state.signal_stop)
                if risk>0:
                    return episode.direction,reward/risk
        return None
    if not episode.armed:
        return None
    reference_volume=median(volumes[-v:])
    path=closes[-e-1:]
    distance=sum(abs(b-a) for a,b in zip(path,path[1:]))
    efficiency=abs(path[-1]-path[0])/distance if distance>0 else 1
    atr=leader_volatility(state,config,timestamp)
    direction=1 if state.mark<prior_low else -1 if state.mark>prior_high else 0
    output_direction=-direction if getattr(config,"auction_rebreak_continuation",False) else direction
    long_instruments=getattr(config,"auction_long_instrument_ids",())
    short_instruments=getattr(config,"auction_short_instrument_ids",())
    allowed=(output_direction>0 and getattr(config,"auction_allow_long",True) and (not long_instruments or str(state.instrument_id) in long_instruments)) or (output_direction<0 and getattr(config,"auction_allow_short",True) and (not short_instruments or str(state.instrument_id) in short_instruments))
    context_return=0.0
    if getattr(config,"auction_require_trend_exhaustion",False):
        horizon=config.auction_context_minutes
        if len(closes)<horizon+1 or min(closes[-1],closes[-horizon-1])<=0:
            return None
        context_return=log(closes[-1]/closes[-horizon-1])
        context_product=direction*context_return
        allowed=allowed and (context_product>0 if getattr(config,"auction_context_follow_trend",False) else context_product<0)
        context_bps=abs(context_return)*10000
        allowed=allowed and getattr(config,"auction_context_min_bps",0)<=context_bps<=getattr(config,"auction_context_max_bps",float("inf"))
    if allowed and atr>0 and getattr(config,"auction_min_efficiency",0)<=efficiency<=config.auction_max_efficiency and reference_volume>0 and state.bar_volume>=config.auction_high_volume_ratio*reference_volume:
        episode.armed,episode.active=False,True
        episode.direction,episode.started=direction,timestamp
        episode.prior_context_return=context_return
        episode.accepted_ts,episode.accepted_close=0,0
        episode.low,episode.high,episode.atr=prior_low,prior_high,atr
        episode.context_ts=state.slow_context.completed_ts if state.slow_context is not None else state.last_ts-60_000_000_000
        episode.volume_reference,episode.excursion_volume=reference_volume,state.bar_volume
        episode.extreme=state.bar_low if direction>0 else state.bar_high
        episode.efficiency=efficiency
    return None


class CompletedRangeATR:
    """Only complete, contiguous prior blocks can publish volatility context."""
    def __init__(self,stride,length):
        self.stride,self.length=stride,length
        self.bucket=None
        self.count=self.last_ts=self.completed_ts=0
        self.high=self.low=self.close=self.atr=0.0
        self.previous_close=None
        self.valid=True

    def observe(self,timestamp,high,low,close):
        if self.bucket is not None:
            if timestamp<=self.last_ts:
                return
            if timestamp-self.last_ts!=60_000_000_000:
                self.valid=False
                return
        bucket=timestamp//(self.stride*60_000_000_000)
        if bucket!=self.bucket:
            if self.bucket is not None:
                if self.count==self.stride and bucket==self.bucket+1:
                    previous=self.close if self.previous_close is None else self.previous_close
                    tr=max(self.high-self.low,abs(self.high-previous),abs(self.low-previous))
                    self.atr=tr if not self.atr else self.atr+(tr-self.atr)/self.length
                    self.completed_ts=self.last_ts
                self.previous_close=self.close
            self.bucket,self.count,self.high,self.low=bucket,1,high,low
        else:
            self.count+=1;self.high=max(self.high,high);self.low=min(self.low,low)
        self.close,self.last_ts=close,timestamp

    def fresh(self,timestamp):
        return self.valid and self.atr>0 and self.completed_ts<timestamp and 0<timestamp-self.completed_ts<=self.stride*60_000_000_000


def leader_volatility(state,config,timestamp):
    if getattr(config,"leader_volatility_stride",1)==1:
        return state.prior_atr
    context=state.slow_context
    return context.atr if context is not None and context.fresh(timestamp) else 0


def ratio_traversals(prior,center,width):
    """Completed hysteretic traversals in an already-known reference path."""
    previous=count=0
    for value in prior:
        zone=1 if value>=center+width else -1 if value<=center-width else 0
        if zone:
            if previous and zone!=previous:
                count+=1
            previous=zone
    return count


class FrozenRatioReversal:
    """Current ratio never enters its own reference; episode reference is frozen."""
    def __init__(self,config):
        self.config=config
        self.history=deque(maxlen=config.ratio_lookback)
        self.last_ts=0
        self.armed=True
        self.waiting=False
        self.mean=self.scale=self.extreme=0.0
        self.sign=self.started=0
        self.highs=self.lows=()
        self.reference_drift=0.0
        self.reference_traversals=0

    def advance(self,timestamp,states):
        empty=[(s,None) for s in states]
        if timestamp<=self.last_ts:
            return empty
        self.last_ts=timestamp
        a,b=states
        ratio=log(a.mark/b.mark)
        prior=tuple(self.history)
        self.history.append(ratio)
        if len(prior)<self.config.ratio_lookback:
            return empty
        center=sum(prior)/len(prior)
        scale=sqrt(sum((x-center)**2 for x in prior)/len(prior))
        if scale<=1e-8:
            return empty
        if not self.armed and not self.waiting and abs(ratio-center)<=self.config.ratio_rearm_z*scale:
            self.armed=True
        if self.waiting:
            self.highs=tuple(max(x,s.mark) for x,s in zip(self.highs,states))
            self.lows=tuple(min(x,s.mark) for x,s in zip(self.lows,states))
            if self.sign*(ratio-self.extreme)>0:
                self.extreme=ratio
            remaining=self.sign*(ratio-self.mean)
            if remaining<=self.config.ratio_min_gap_bps/10000 or timestamp-self.started>self.config.setup_ttl_minutes*60_000_000_000:
                self.waiting=False
                return empty
            recovered=self.sign*(self.extreme-ratio)
            if timestamp<=self.started or recovered<max(.25*self.scale,self.config.ratio_recovery_fraction*abs(self.extreme-self.mean)):
                return empty
            self.reference_traversals=ratio_traversals(prior,self.mean,self.config.ratio_rearm_z*self.scale)
            if self.reference_traversals<getattr(self.config,"ratio_min_prior_traversals",0):
                return empty
            signals=[]
            for index,state in enumerate(states):
                direction=(-self.sign,self.sign)[index]
                move=state.mark-self.lows[index] if direction>0 else self.highs[index]-state.mark
                confirmed=direction*(state.mark-state.previous_close)>0 and move>=max(self.config.recovery_atr*state.prior_atr,state.mark*self.config.min_recovery_bps/10000)
                confirmed=confirmed and (direction>0 or getattr(self.config,"ratio_allow_short",True))
                state.signal_reversal_score=move/state.prior_atr if state.prior_atr>0 else 0
                signals.append((state,(direction,move/state.prior_atr) if confirmed and state.prior_atr>0 else None))
            if getattr(self.config,"ratio_pair_mode",False) and not all(v is not None for _,v in signals):
                return empty
            if any(v is not None for _,v in signals):
                self.waiting=False
            return signals
        half=len(prior)//2
        drift=abs(sum(prior[half:])/len(prior[half:])-sum(prior[:half])/half)/scale
        if self.armed and drift<=getattr(self.config,"ratio_max_drift_scale",1) and abs(ratio-center)>=max(self.config.ratio_entry_z*scale,self.config.ratio_min_gap_bps/10000):
            self.mean,self.scale,self.extreme=center,scale,ratio
            self.reference_drift=drift
            self.sign=1 if ratio>center else -1
            self.started=timestamp
            self.highs=self.lows=tuple(s.mark for s in states)
            self.waiting,self.armed=True,False
        return empty


def leader_pullback_signals(states,config,timestamp):
    """Select using histories ending BEFORE the current recovery bar."""
    candidates=[]
    direction=-1 if getattr(config,"leader_short_mode",False) else 1
    for state in states:
        state.leader_eligible=False
        state.signal_atr=leader_volatility(state,config,timestamp)
        prior=list(state.closes)[:-1]
        if len(prior)<=config.slow_horizon or state.signal_atr<=0:
            state.setup_side=0
            continue
        state.leader_slow_return=log(prior[-1]/prior[-config.slow_horizon-1])
        strength=log(prior[-1]/prior[-61])
        score=direction*strength/(state.signal_atr/prior[-1]*sqrt(60/getattr(config,"leader_volatility_stride",1)))
        state.leader_score=score
        candidates.append((score,strength,state))
    if len(candidates)!=2:
        return [(s,None) for s in states]
    candidates.sort(key=lambda row:row[0],reverse=True)
    score,strength,leader=candidates[0]
    eligible=direction*strength>0 and direction*leader.leader_slow_return>0 and score>=getattr(config,"leader_min_strength",.5) and score>candidates[1][0]
    leader.leader_eligible=eligible
    signals=[]
    for state in states:
        prior=list(state.closes)[:-1]
        if len(prior)<61:
            signals.append((state,None));continue
        if (direction>0 and state.mark>=max(prior[-15:])) or (direction<0 and state.mark<=min(prior[-15:])):
            state.leader_armed=True
        if state is not leader or not eligible:
            state.setup_side=0
            signals.append((state,None));continue
        signal=None
        if state.setup_side:
            state.setup_extreme=min(state.setup_extreme,state.bar_low) if direction>0 else max(state.setup_extreme,state.bar_high)
            if timestamp-state.setup_started>config.setup_ttl_minutes*60_000_000_000:
                state.setup_side=0
            elif timestamp>state.setup_started and direction*(state.mark-state.previous_close)>0 and direction*(state.mark-state.setup_extreme)>=max(config.recovery_atr*state.signal_atr,state.mark*config.min_recovery_bps/10000) and (direction>0 or state.mark<state.previous_low):
                state.signal_stop=state.setup_extreme-direction*.5*state.signal_atr
                state.signal_context_ts=state.slow_context.completed_ts if state.slow_context is not None else state.last_ts-60_000_000_000
                state.setup_side=0
                state.leader_armed=False
                signal=(direction,score)
        elif state.leader_armed and direction*(state.mark-prior[-3])<0 and ((max(prior[-5:])-state.mark) if direction>0 else (state.mark-min(prior[-5:])))>=config.leader_pullback_atr*state.signal_atr:
            state.setup_side,state.setup_started,state.setup_extreme=direction,timestamp,state.bar_low if direction>0 else state.bar_high
        signals.append((state,signal))
    return signals


class RollingCrossRegression:
    """Bounded rolling moments of already-completed cross-impact outcomes."""
    def __init__(self,window,minimum):
        self.window,self.minimum = window,minimum
        self.samples = deque()
        self.sx=self.sy=self.sxx=self.syy=self.sxy=0.0

    def add(self,x,y):
        if len(self.samples) == self.window:
            a,b=self.samples.popleft()
            self.sx-=a;self.sy-=b;self.sxx-=a*a;self.syy-=b*b;self.sxy-=a*b
        self.samples.append((x,y))
        self.sx+=x;self.sy+=y;self.sxx+=x*x;self.syy+=y*y;self.sxy+=x*y

    def predict(self,x):
        n=len(self.samples)
        if n < self.minimum:
            return None
        vx=self.sxx-self.sx*self.sx/n
        vy=self.syy-self.sy*self.sy/n
        covariance=self.sxy-self.sx*self.sy/n
        if min(vx,vy) <= 1e-16:
            return None
        beta=covariance/vx
        if not isfinite(beta) or abs(beta)>4:
            return None
        prediction=self.sy/n+beta*(x-self.sx/n)
        residual=sqrt(max((vy-beta*covariance)/n,1e-12))
        return prediction,covariance/sqrt(vx*vy),residual


class MatureCrossImpact:
    """A predictor at t is trained only when its entire t→t+H outcome exists."""
    def __init__(self,horizon,window,minimum,calibration_minimum=None,use_calibrated=False,min_corr=.15):
        self.horizon=horizon
        self.prices=deque(maxlen=horizon+1)
        self.pending=deque()
        self.models=(RollingCrossRegression(window,minimum),RollingCrossRegression(window,minimum))
        self.calibrators=(RollingCrossRegression(window,calibration_minimum or minimum),RollingCrossRegression(window,calibration_minimum or minimum))
        self.use_calibrated,self.min_corr=use_calibrated,min_corr
        self.last_ts=self.last_matured_ts=0
        self.valid=True

    def advance(self,timestamp,a,b):
        if min(a,b)<=0 or not all(isfinite(v) for v in (a,b)) or (self.last_ts and timestamp-self.last_ts != 60_000_000_000):
            self.valid=False
            return None,None
        self.last_ts=timestamp
        self.prices.append((a,b))
        while self.pending and self.pending[0][0]<=timestamp:
            due,xa,xb,pa,pb,old_predictions=self.pending.popleft()
            if due != timestamp:
                self.valid=False
                return None,None
            outcomes=(log(a/pa),log(b/pb))
            self.models[0].add(xb,outcomes[0])
            self.models[1].add(xa,outcomes[1])
            for calibrator,prediction,outcome in zip(self.calibrators,old_predictions,outcomes):
                if prediction is not None:
                    calibrator.add(prediction[0],outcome)
            self.last_matured_ts=due
        if len(self.prices)<=self.horizon:
            return None,None
        olda,oldb=self.prices[0]
        xa,xb=log(a/olda),log(b/oldb)
        predictions=(self.models[0].predict(xb),self.models[1].predict(xa))
        self.pending.append((timestamp+self.horizon*60_000_000_000,xa,xb,a,b,predictions))
        if not self.use_calibrated:
            return predictions
        calibrated=[]
        for raw,model in zip(predictions,self.calibrators):
            estimate=model.predict(raw[0]) if raw is not None and abs(raw[1])>=self.min_corr else None
            if estimate is None or estimate[1]<self.min_corr or estimate[0]*raw[0]<=0:
                calibrated.append(None)
            else:
                calibrated.append(estimate)
        return tuple(calibrated)


def forecast_episode(state,config,estimate):
    state.forecast_valid=estimate is not None
    if estimate is None:
        return None
    prediction,corr,noise=estimate
    state.forecast=prediction
    state.forecast_correlation=corr
    reference=tuple(list(state.forecasts)[-config.rank_lookback:])
    rank=empirical_rank(prediction,reference)
    state.forecasts.append(prediction)
    if len(reference)<config.rank_lookback:
        return None
    if abs(prediction)*10000<config.min_forecast_bps*.5 or .3<=rank<=.7 or prediction*state.forecast_sign<0:
        state.forecast_armed=True
    if not state.forecast_armed or abs(corr)<config.min_forecast_correlation or abs(prediction)*10000<config.min_forecast_bps:
        return None
    direction=1 if prediction>0 and rank>=config.forecast_rank_threshold else -1 if prediction<0 and rank<=1-config.forecast_rank_threshold else 0
    if not direction:
        return None
    state.forecast_armed,state.forecast_sign=False,direction
    state.signal_target=state.mark*exp(prediction)
    return direction,abs(prediction)/max(noise,1e-6)


def empirical_rank(value, history):
    """The current observation never enters its own reference distribution."""
    return (sum(x < value for x in history)+.5*sum(x == value for x in history))/len(history) if history else .5


def correlation(xs, ys):
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    xx = sum((x-mx)**2 for x in xs)
    yy = sum((y-my)**2 for y in ys)
    return sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sqrt(xx*yy) if xx > 0 and yy > 0 else 0.0


def hedge_ratio(xs,ys):
    """OLS return hedge, from observations preceding the current signal."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    mx,my = sum(xs)/len(xs),sum(ys)/len(ys)
    variance = sum((y-my)**2 for y in ys)
    beta = sum((x-mx)*(y-my) for x,y in zip(xs,ys))/variance if variance > 0 else 0
    return beta if .25 <= beta <= 4 else None


def hedge_fractions(base,beta):
    return 2*base/(1+beta),2*base*beta/(1+beta)


def hedged_rank_gap(current_a,current_b,prior_a,prior_b,beta):
    reference = tuple(x-beta*y for x,y in zip(prior_a,prior_b))
    return 2*empirical_rank(current_a-beta*current_b,reference)-1


def mean_reverting_spread(history):
    """Past-only AR(1) decay and repeated median crossing, not correlation alone."""
    if len(history) < 20:
        return False
    xs,ys = history[:-1],history[1:]
    mx,my = sum(xs)/len(xs),sum(ys)/len(ys)
    variance = sum((x-mx)**2 for x in xs)
    if variance <= 0:
        return False
    phi = sum((x-mx)*(y-my) for x,y in zip(xs,ys))/variance
    center = median(history)
    crossings = sum((x-center)*(y-center)<0 for x,y in zip(xs,ys))
    return 0 < phi < .98 and crossings >= 4


def pair_sides(rank_gap):
    return (OrderSide.SELL, OrderSide.BUY) if rank_gap > 0 else (OrderSide.BUY, OrderSide.SELL)


def passive_entry_price(mark, side, tick, offset_bps):
    """A sub-tick percentage must never round the limit back to the mark."""
    distance = max(mark*offset_bps/10000,tick)
    return mark-distance if side == OrderSide.BUY else mark+distance


def rounded_passive_quote(mark,side,tick,offset_bps,rounder):
    for steps in (1,2,4):
        quote = rounder(passive_entry_price(mark,side,steps*tick,offset_bps))
        separation = mark-float(quote) if side == OrderSide.BUY else float(quote)-mark
        if separation >= tick*(1-1e-8):
            return quote
    return None


def price_dislocation(gap,ratio,history,rank_threshold,min_bps):
    target = median(history)
    rank = empirical_rank(ratio,history)
    aligned = ratio > target and rank >= rank_threshold if gap > 0 else ratio < target and rank <= 1-rank_threshold
    return aligned and abs(ratio-target)*10000 >= min_bps,target


def ratio_target_reached(sign,ratio,frozen_target):
    return sign*(ratio-frozen_target) <= 0


def recovery_confirmed(sign,ratio,extreme,target,gap,fraction,rank_gap,min_bps):
    distance = sign*(extreme-target)
    return distance > 0 and sign*(extreme-ratio) >= fraction*distance and sign*gap <= rank_gap and sign*(ratio-target)*10000 >= min_bps


def rotation_episode(state,config,timestamp):
    """Fresh own-return percentile episode, then a later real price movement."""
    if not state.ready or state.atr <= 0 or len(state.closes) <= config.trend_horizon:
        return None
    side = state.setup_side
    thrust = getattr(config,"use_rank_thrust_setup",False)
    fade = getattr(config,"fade_rank_thrust",False)
    if side:
        if thrust:
            state.setup_extreme = max(state.setup_extreme,state.mark) if side > 0 else min(state.setup_extreme,state.mark)
        else:
            state.setup_extreme = min(state.setup_extreme,state.mark) if side > 0 else max(state.setup_extreme,state.mark)
        if timestamp-state.setup_started >= config.setup_ttl_minutes*60_000_000_000 or (not fade and side*state.trend_return < config.min_trend_bps/10000):
            state.setup_side = 0
        elif timestamp > state.setup_started:
            recovery = (-side if thrust else side)*(state.mark-state.setup_extreme)
            if thrust:
                inward = config.pullback_rank < state.rank <= 1-config.pullback_rank-.15 if side > 0 else config.pullback_rank+.15 <= state.rank < 1-config.pullback_rank
            else:
                inward = state.rank >= config.pullback_rank+.15 if side > 0 else state.rank <= 1-config.pullback_rank-.15
            minimum = max(config.min_recovery_bps/10000*state.mark,config.recovery_atr*state.atr)
            if thrust:
                if recovery > state.setup_impulse*state.mark*config.thrust_max_pullback_fraction:
                    state.setup_side = 0
                    return None
                minimum = max(minimum,state.setup_impulse*state.mark*config.thrust_min_pullback_fraction)
            if inward and recovery >= minimum:
                if thrust:
                    state.signal_target = state.setup_origin if fade else state.setup_extreme
                    state.signal_stop = state.setup_extreme if fade else state.setup_extreme*(1-side*state.setup_impulse*config.thrust_max_pullback_fraction)
                state.setup_side = 0
                trade_side = -side if fade else side
                score = trade_side*(state.signal_target-state.mark)/state.atr if fade else abs(state.trend_return)/max(state.atr/state.mark,1e-12)
                return trade_side,score
    if not state.setup_side:
        if thrust:
            current_return = state.returns[-1] if state.returns else 0
            long_regime = fade or state.trend_return >= config.min_trend_bps/10000
            short_regime = fade or state.trend_return <= -config.min_trend_bps/10000
            side = 1 if long_regime and state.rank >= 1-config.pullback_rank > state.previous_rank else -1 if short_regime and state.rank <= config.pullback_rank < state.previous_rank else 0
            if side*current_return < config.min_recovery_bps/10000:
                side = 0
            state.setup_impulse = abs(current_return)
            state.setup_origin = state.closes[-getattr(config,"return_horizon",3)-1]
        else:
            side = 1 if state.trend_return >= config.min_trend_bps/10000 and state.rank <= config.pullback_rank < state.previous_rank else -1 if state.trend_return <= -config.min_trend_bps/10000 and state.rank >= 1-config.pullback_rank > state.previous_rank else 0
        if side:
            state.setup_side,state.setup_started,state.setup_extreme = side,timestamp,state.mark
    return None


def structure_bracket_valid(price,target,stop,direction,reward_bps,risk_bps):
    return price > 0 and direction*(target-price) >= price*reward_bps/10000 and direction*(price-stop) >= price*risk_bps/10000


class RankReconvergenceBasket(Strategy):
    """One shared NAV, synchronized signals and ACK-gated actual residual handling."""

    def __init__(self, config: RankReconvergenceBasketConfig):
        super().__init__(config)
        c = config
        if not c.maker_only or c.ratio_complete_taker:
            raise ValueError("Current execution policy requires post-only limits and forbids taker completion")
        if c.screen_family not in {"","wavetrend","connors","squeeze"} or (c.screen_family and (not c.rotation_mode or c.coil_breakout_mode or c.pressure_pullback_mode or c.auction_failure_mode or c.ratio_reversal_mode or c.cross_impact_mode or c.leader_pullback_mode)):
            raise ValueError("Public-family screen requires its own causal portfolio mode")
        if c.coil_breakout_mode and (not c.rotation_mode or c.pressure_pullback_mode or c.auction_failure_mode or c.ratio_reversal_mode or c.cross_impact_mode or c.leader_pullback_mode or not 2<=c.coil_box_bars<=20 or not 2<=c.coil_narrow_lookback<=60 or c.coil_box_bars+c.coil_narrow_lookback>=511 or c.coil_volume_ratio<1):
            raise ValueError("Coil breakout requires its own bounded prior-range mode")
        if c.pressure_pullback_mode and (not c.rotation_mode or c.auction_failure_mode or c.ratio_reversal_mode or c.cross_impact_mode or c.leader_pullback_mode or not 3<=c.pressure_lookback<511 or not 0<c.pressure_threshold<1):
            raise ValueError("Pressure pullback requires its own bounded prior OHLC-volume mode")
        if len(c.instrument_ids) != 2 or len(set(c.instrument_ids)) != 2 or len(c.bar_types) != 2:
            raise ValueError("Exactly two distinct markets are required")
        if len({str(i.venue) for i in c.instrument_ids}) != 1:
            raise ValueError("Both markets must share one venue and account")
        if getattr(c.oms_type,"name",c.oms_type) not in (None,"NETTING"):
            raise ValueError("NETTING is required")
        if max(c.rank_lookback,c.return_horizon,c.price_lookback) > 1023 or min(c.rank_lookback,c.price_lookback) < 3:
            raise ValueError("Invalid retained-history horizon")
        if not .5 < c.entry_price_rank < 1:
            raise ValueError("Invalid extreme price-rank threshold")
        if not 0 < c.recovery_fraction < 1 or not 0 <= c.recovery_rank_gap < c.entry_rank_gap:
            raise ValueError("Invalid later-bar price recovery confirmation")
        if not 0 < c.exit_rank_gap < c.rearm_rank_gap < c.entry_rank_gap < 1:
            raise ValueError("Invalid rank hysteresis")
        if not -1 <= c.min_return_correlation <= 1:
            raise ValueError("Invalid correlation floor")
        if not 0 < c.pullback_rank < .35 or c.trend_horizon > 1023:
            raise ValueError("Invalid rotation horizons or rank extreme")
        if not 0 < c.thrust_min_pullback_fraction < c.thrust_max_pullback_fraction < 1:
            raise ValueError("Invalid controlled thrust pullback")
        if c.use_structure_bracket and not (c.rotation_mode and c.use_rank_thrust_setup):
            raise ValueError("Frozen structure bracket requires rank-thrust rotation")
        if c.fade_rank_thrust and not (c.rotation_mode and c.use_rank_thrust_setup and c.use_structure_bracket):
            raise ValueError("Rank-exhaustion fade requires actual frozen price structure")
        if c.cross_impact_mode and (not c.rotation_mode or c.use_structure_bracket or c.fade_rank_thrust):
            raise ValueError("Cross-impact uses its own forecast, not old observed-thrust targets")
        if not 2 <= c.forecast_horizon <= 60 or not 3 <= c.forecast_min_observations <= c.forecast_lookback <= 900 or not .5<c.forecast_rank_threshold<1 or not 0<c.min_forecast_correlation<1:
            raise ValueError("Invalid bounded online forecast controls")
        if not 3<=c.calibration_min_observations<=c.forecast_lookback:
            raise ValueError("Calibration requires bounded, matured ex-ante forecasts")
        if c.leader_pullback_mode and (not c.rotation_mode or c.cross_impact_mode or not 60<=c.slow_horizon<=1023):
            raise ValueError("Leader pullback requires its own causal rotation mode")
        if c.leader_volatility_stride>60 or 60%c.leader_volatility_stride:
            raise ValueError("Leader volatility blocks must divide one hour")
        if c.auction_failure_mode and (not c.rotation_mode or c.leader_pullback_mode or c.ratio_reversal_mode or c.cross_impact_mode or not 3<=min(c.auction_range_lookback,c.auction_efficiency_lookback,c.auction_volume_lookback)<=max(c.auction_range_lookback,c.auction_efficiency_lookback,c.auction_volume_lookback)<512 or not 0<c.auction_max_efficiency<1 or c.auction_high_volume_ratio<1 or not 0<c.auction_return_volume_ratio<1):
            raise ValueError("Failed auction requires its own bounded prior price-volume mode")
        if not isfinite(c.auction_stop_buffer_atr) or c.auction_stop_buffer_atr<0:
            raise ValueError("Auction volatility padding must be finite and nonnegative")
        if not isfinite(c.auction_min_efficiency) or not 0<=c.auction_min_efficiency<c.auction_max_efficiency:
            raise ValueError("Auction efficiency requires finite ordered nonnegative bounds")
        if not 3<=c.auction_context_minutes<=1022:
            raise ValueError("Auction context must fit bounded completed-price history")
        for direction_instruments in (c.auction_long_instrument_ids,c.auction_short_instrument_ids):
            if len(set(direction_instruments))!=len(direction_instruments) or not set(direction_instruments).issubset({str(i) for i in c.instrument_ids}):
                raise ValueError("Auction direction instruments must be unique configured markets")
        if not isfinite(c.auction_context_min_bps) or not isfinite(c.auction_context_max_bps) or not 0<=c.auction_context_min_bps<c.auction_context_max_bps:
            raise ValueError("Auction context magnitude requires finite ordered nonnegative bounds")
        if c.ratio_reversal_mode and (not c.rotation_mode or c.cross_impact_mode or c.leader_pullback_mode or not 10<=c.ratio_lookback<=900 or not 0<c.ratio_rearm_z<c.ratio_entry_z or not 0<c.ratio_recovery_fraction<1):
            raise ValueError("Frozen ratio reversal requires its own bounded mode")
        if c.ratio_pair_mode and not c.ratio_reversal_mode:
            raise ValueError("Paired ratio exposure requires the frozen ratio episode")
        if c.ratio_sequential_entry:
            raise ValueError("Sequential entry is unavailable under maker-only execution")
        if not 0<=c.ratio_min_prior_traversals<c.ratio_lookback:
            raise ValueError("Invalid bounded prior ratio traversal count")
        targets = 2 if c.ratio_pair_mode or not c.rotation_mode else 1
        if c.order_fraction > 1 or c.leverage < 1 or targets*c.leverage*c.order_fraction > c.max_equivalent_leverage:
            raise ValueError("Both paired targets must fit the shared gross ceiling")
        if not .01 <= c.leg_stop_pct < 100:
            raise ValueError("Invalid actual-position stop")
        self.assets = {}
        self.maker_reduce_ids=set()
        self.current_reduce_ids=set()
        self.maker_reduce_last={}
        self.maker_reduce_retry={}
        self.maker_reduce_oversize={}
        self.unclosable_exits={}
        for ident, source in zip(c.instrument_ids,c.bar_types):
            if source.instrument_id != ident or source.spec.timedelta != timedelta(minutes=1):
                raise ValueError("Each market requires its matching one-minute execution bars")
            self.assets[ident] = AssetState(ident, source)
        self.phase = "FLAT"
        self.faulted = False
        self.armed = True
        self.episode_sign = 0
        self.last_evaluation_ts = 0
        self.entry_deadline = 0
        self.opened_at = 0
        self.opening_ids = set()
        self._dispatching = False
        self._draining_close = self._drain_requested = False
        self.cancel_requested = set()
        self.active_id = None
        self.impact=MatureCrossImpact(c.forecast_horizon,c.forecast_lookback,c.forecast_min_observations,c.calibration_min_observations,c.calibrate_forecasts,c.min_forecast_correlation)
        self.forecast_deadline=0
        self.ratio_episode=FrozenRatioReversal(c)
        self.open_ratio_mean=self.open_ratio_extreme=0.0
        self.open_ratio_scale=0.0
        self.open_ratio_sign=0
        self.passive_exit_deadline=0
        self.auction_normal_exit_pending=False
        self.auction_normal_exit_ids=set()
        self.open_ratio_started=0
        self.pair_origin_ns=0
        self.price_history = deque(maxlen=1024)
        self.signal_target_ratio = self.entry_target_ratio = 0.0
        self.signal_beta = self.setup_beta = self.entry_beta = 1.0
        self.setup_sign,self.setup_ratio,self.setup_target,self.setup_started,self.setup_deadline = 0,0.0,0.0,0,0

    def on_start(self):
        for state in self.assets.values():
            state.instrument = self.cache.instrument(state.instrument_id)
            if state.instrument is None:
                self.faulted = True
                self.stop()
                return
        if any(self._position(s) is not None or self._orders(s) for s in self.assets.values()):
            self.faulted = True
            self._close_pair()
        start = self.clock.utc_now()-timedelta(days=self.config.warmup_days)
        for state in self.assets.values():
            self.request_bars(state.bar_type,start=start)
            self.subscribe_bars(state.bar_type)

    def on_historical_data(self,data):
        if isinstance(data,Bar):
            state = self.assets.get(data.bar_type.instrument_id)
            if state is not None and data.bar_type == state.bar_type:
                self._observe(state,data)

    def _observe(self,state,bar):
        if bar.ts_event <= state.last_ts:
            return
        close = float(bar.close)
        previous = state.closes[-1] if state.closes else close
        high,low = float(getattr(bar,"high",close)),float(getattr(bar,"low",close))
        if not all(isfinite(v) and v>0 for v in (close,high,low)) or high<low:
            self.faulted=True
            self._close_pair()
            return False
        tr = max(high-low,abs(high-previous),abs(low-previous))
        state.previous_low,state.bar_high=state.bar_low,high
        volume=float(getattr(bar,"volume",0))
        if not isfinite(volume) or volume<0:
            self.faulted=True
            self._close_pair()
            return False
        state.bar_volume=volume
        state.highs.append(high);state.lows.append(low);state.volumes.append(volume)
        state.prior_atr,state.bar_low,state.previous_close=state.atr,low,previous
        state.atr = tr if not state.atr else state.atr+(tr-state.atr)/getattr(self.config,"atr_length",30)
        if getattr(self.config,"leader_volatility_stride",1)>1:
            if state.slow_context is None:
                state.slow_context=CompletedRangeATR(self.config.leader_volatility_stride,self.config.leader_slow_atr_length)
            state.slow_context.observe(bar.ts_event,high,low,close)
            if not state.slow_context.valid:
                self.faulted=True
                self._close_pair()
                return False
        state.previous_rank = state.rank
        h, n = self.config.return_horizon, self.config.rank_lookback
        if len(state.closes) >= h and close > 0 and state.closes[-h] > 0:
            value = log(close/state.closes[-h])
            state.ready = len(state.returns) >= n
            if state.ready:
                state.prior_returns = tuple(list(state.returns)[-n:])
                state.rank = empirical_rank(value,state.prior_returns)
            state.returns.append(value)
        state.closes.append(close)
        state.mark, state.last_ts = close, bar.ts_event
        if getattr(self.config,"screen_family",""):
            if state.screen is None:state.screen=PublicIndicatorState(self.config)
            state.screen.observe(bar.ts_event,high,low,close)
        horizon = getattr(self.config,"trend_horizon",60)
        state.trend_return = log(close/state.closes[-horizon-1]) if len(state.closes) > horizon else 0
        return True

    def on_bar(self,bar):
        state = self.assets.get(bar.bar_type.instrument_id)
        if state is None or bar.bar_type != state.bar_type or state.instrument is None or bar.ts_event <= state.last_ts:
            return
        if state.last_live_ts and bar.ts_event-state.last_live_ts > 120_000_000_000:
            self.faulted = True
            self._close_pair()
        if self._observe(state,bar) is False:
            return
        state.last_live_ts = bar.ts_event
        if any(s.last_live_ts and bar.ts_event-s.last_live_ts > 120_000_000_000 for s in self.assets.values()):
            self.faulted = True
            self._close_pair()
        if getattr(self.config,"ratio_pair_mode",False):
            if self.phase=="CLOSING":
                self._close_pair()
            if any(s.last_ts!=bar.ts_event for s in self.assets.values()) or bar.ts_event<=self.last_evaluation_ts:
                return
            self.last_evaluation_ts=bar.ts_event
            signals=self.ratio_episode.advance(bar.ts_event,list(self.assets.values()))
            self._manage_ratio_pair(bar.ts_event)
            if self.phase=="FLAT" and not self.faulted and any(v is not None for _,v in signals):
                self.signal_target_ratio=self.ratio_episode.mean
                self.signal_beta=1.0
                self.open_ratio_mean,self.open_ratio_extreme=self.ratio_episode.mean,self.ratio_episode.extreme
                self.open_ratio_scale,self.open_ratio_sign=self.ratio_episode.scale,self.ratio_episode.sign
                self.open_ratio_started=self.ratio_episode.started
                self._open_pair(self.ratio_episode.sign,bar.ts_event)
            return
        if self.config.rotation_mode:
            if self.phase == "CLOSING":
                self._close_pair()
            elif not getattr(self.config,"screen_family","") and not getattr(self.config,"coil_breakout_mode",False) and not getattr(self.config,"pressure_pullback_mode",False) and not getattr(self.config,"cross_impact_mode",False) and not getattr(self.config,"leader_pullback_mode",False) and not getattr(self.config,"ratio_reversal_mode",False) and not getattr(self.config,"auction_failure_mode",False) and all(s.last_ts == bar.ts_event for s in self.assets.values()):
                self._manage_rotation(bar.ts_event)
        else:
            self._manage_pair(bar.ts_event)
        if any(s.last_ts != bar.ts_event for s in self.assets.values()) or bar.ts_event <= self.last_evaluation_ts:
            return
        self.last_evaluation_ts = bar.ts_event
        if self.config.rotation_mode:
            if getattr(self.config,"screen_family",""):
                signals=[(s,public_indicator_signal(s,self.config,bar.ts_event)) for s in self.assets.values()]
                self._manage_rotation(bar.ts_event)
            elif getattr(self.config,"coil_breakout_mode",False):
                signals=[(s,coil_breakout_signal(s,self.config,bar.ts_event)) for s in self.assets.values()]
                self._manage_rotation(bar.ts_event)
            elif getattr(self.config,"pressure_pullback_mode",False):
                if getattr(self.config,"pressure_relative_filter",False):
                    update_prior_relative_returns(list(self.assets.values()),self.config.pressure_lookback)
                signals=[(s,pressure_pullback_signal(s,self.config,bar.ts_event)) for s in self.assets.values()]
                self._manage_rotation(bar.ts_event)
            elif getattr(self.config,"auction_failure_mode",False):
                signals=[(s,failed_auction_signal(s,self.config,bar.ts_event)) for s in self.assets.values()]
                self._manage_rotation(bar.ts_event)
            elif getattr(self.config,"ratio_reversal_mode",False):
                signals=self.ratio_episode.advance(bar.ts_event,list(self.assets.values()))
                self._manage_rotation(bar.ts_event)
            elif getattr(self.config,"leader_pullback_mode",False):
                signals=leader_pullback_signals(list(self.assets.values()),self.config,bar.ts_event)
                self._manage_rotation(bar.ts_event)
            elif getattr(self.config,"cross_impact_mode",False):
                states=list(self.assets.values())
                estimates=self.impact.advance(bar.ts_event,states[0].mark,states[1].mark)
                if not self.impact.valid:
                    self.faulted=True
                    self._close_pair()
                    return
                signals=[(s,forecast_episode(s,self.config,v)) for s,v in zip(states,estimates)]
                self._manage_rotation(bar.ts_event)
            else:
                signals = [(s,rotation_episode(s,self.config,bar.ts_event)) for s in self.assets.values()]
            signals = [(s,v) for s,v in signals if v is not None]
            if self.phase in {"OPEN","OPENING"}:
                active = self.assets[self.active_id]
                if any(s is active and (v[0] > 0) != (active.side == OrderSide.BUY) for s,v in signals):
                    self._close_pair()
            elif self.phase == "FLAT" and not self.faulted and signals:
                for state,value in sorted(signals,key=lambda item:item[1][1],reverse=True):
                    if self._open_rotation(state,value[0],bar.ts_event):
                        break
            return
        a,b = self.assets.values()
        if min(a.mark,b.mark) <= 0:
            self.faulted = True
            self._close_pair()
            return
        beta = self.setup_beta if self.phase == "WAITING" else self.entry_beta if self.phase == "OPEN" else hedge_ratio(a.prior_returns,b.prior_returns) if self.config.use_frozen_hedge_ratio else 1.0
        prior_prices = tuple(list(self.price_history)[-self.config.price_lookback:])
        self.price_history.append((log(a.mark),log(b.mark)))
        if beta is None:
            return
        ratio = log(a.mark)-beta*log(b.mark)
        price_window = tuple(x-beta*y for x,y in prior_prices)
        if not all(s.ready for s in self.assets.values()):
            return
        gap = a.rank-b.rank
        if self.config.use_hedged_return_rank:
            gap = hedged_rank_gap(a.returns[-1],b.returns[-1],a.prior_returns,b.prior_returns,beta)
        if abs(gap) <= self.config.rearm_rank_gap or gap*self.episode_sign < 0:
            self.armed = True
        if self.phase == "WAITING":
            self._consider_recovery(gap,ratio,bar.ts_event,correlation(a.prior_returns,b.prior_returns))
            return
        if self.phase == "OPEN":
            reached = ratio_target_reached(self.episode_sign,ratio,self.entry_target_ratio) if self.config.use_price_reconvergence else abs(gap) <= self.config.exit_rank_gap or gap*self.episode_sign <= 0
            if reached:
                self._close_pair()
            return
        if self.faulted or self.phase != "FLAT" or not self.armed:
            return
        if abs(gap) >= self.config.entry_rank_gap and correlation(a.prior_returns,b.prior_returns) >= self.config.min_return_correlation:
            if self.config.require_mean_reverting_spread and not mean_reverting_spread(price_window):
                return
            if self.config.use_price_reconvergence:
                if len(price_window) < self.config.price_lookback:
                    return
                valid,target = price_dislocation(gap,ratio,price_window,self.config.entry_price_rank,self.config.min_reversion_bps)
                if not valid:
                    return
                self.signal_target_ratio = target
                self.signal_beta = beta
                if self.config.confirm_price_recovery:
                    self.phase,self.armed = "WAITING",False
                    self.setup_sign = 1 if gap > 0 else -1
                    self.setup_beta = beta
                    self.episode_sign = self.setup_sign
                    self.setup_ratio,self.setup_target,self.setup_started = ratio,target,bar.ts_event
                    self.setup_deadline = bar.ts_event+self.config.setup_ttl_minutes*60_000_000_000
                    return
            self._open_pair(gap,bar.ts_event)

    def _consider_recovery(self,gap,ratio,timestamp,prior_correlation):
        if timestamp <= self.setup_started:
            return
        if timestamp >= self.setup_deadline or ratio_target_reached(self.setup_sign,ratio,self.setup_target):
            self.phase,self.armed = "FLAT",False
            return
        c = self.config
        if prior_correlation >= c.min_return_correlation and recovery_confirmed(self.setup_sign,ratio,self.setup_ratio,self.setup_target,gap,c.recovery_fraction,c.recovery_rank_gap,c.min_reversion_bps):
            self.signal_target_ratio = self.setup_target
            self.signal_beta = self.setup_beta
            self.phase = "FLAT"
            self._open_pair(self.setup_sign,timestamp)

    def _orders(self,state):
        return list(self.cache.orders_open(instrument_id=state.instrument_id,strategy_id=self.id))+list(self.cache.orders_inflight(instrument_id=state.instrument_id,strategy_id=self.id))

    def _position(self,state):
        positions = self.cache.positions_open(instrument_id=state.instrument_id,strategy_id=self.id)
        return positions[0] if positions else None

    def _quantity(self,state,price,fraction=None):
        try:
            snapshot_ids=list(self.config.instrument_ids)
            selected={str(instrument_id) for instrument_id in snapshot_ids}
            for position in self.cache.positions_open():
                instrument_id=position.instrument_id
                if str(instrument_id) not in selected:
                    snapshot_ids.append(instrument_id)
                    selected.add(str(instrument_id))
            snapshot = account_exposure_snapshot(self.portfolio,self.cache,snapshot_ids)
            c, instrument = self.config,state.instrument
            decision = capital_fraction_decision(initial_capital=c.initial_capital,leverage=c.leverage,order_fraction=c.order_fraction if fraction is None else fraction,max_total_exposure_fraction=c.max_total_exposure_fraction,max_equivalent_leverage=c.max_equivalent_leverage,current_equity=snapshot.current_equity,current_gross_exposure=snapshot.current_gross_exposure,reserved_open_order_exposure=snapshot.reserved_open_order_exposure,price=price,contract_multiplier=float(instrument.multiplier))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,rounder=lambda raw:instrument.make_qty(raw,round_down=True))
            minimums = validate_order_minimums(quantity=float(quantity),price=price,contract_multiplier=float(instrument.multiplier),min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None)
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG,instrument_id=str(state.instrument_id),error=error)
            return None
        emit_order_sizing_approved(strategy_slug=STRATEGY_SLUG,instrument_id=str(state.instrument_id),context={"target_notional":decision.target_notional,"current_equity":snapshot.current_equity,"current_gross_exposure":snapshot.current_gross_exposure,"reserved_open_order_exposure":snapshot.reserved_open_order_exposure,"maximum_notional":decision.maximum_notional,"quantity":float(quantity),"actual_notional":minimums.actual_notional})
        return quantity

    def _exit_quantity(self,state,position,price):
        """Maker exit quantity for the actual inventory, or None for an unclosable residual.

        Re-evaluated on every drain so a changed position, price or rule resumes the exit;
        the rejection event is reported once per residual.
        """
        if not hasattr(self,"unclosable_exits"):self.unclosable_exits={}
        instrument=state.instrument
        actual=float(position.quantity)
        min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None
        min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None
        quantity,error=plan_exit_quantity(quantity=float(instrument.make_qty(actual,round_down=True)),price=price,venue=state.instrument_id.venue.value,size_increment=float(instrument.size_increment),multiplier=float(instrument.multiplier),min_quantity=min_quantity,min_notional=min_notional)
        if error is None:
            self.unclosable_exits.pop(state.instrument_id,None)
            return instrument.make_qty(quantity)
        key=(actual,min_quantity,min_notional)
        if self.unclosable_exits.get(state.instrument_id)!=key:
            self.unclosable_exits[state.instrument_id]=key
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG,instrument_id=str(state.instrument_id),error=error,context={"reduce_only":True,"position_quantity":actual})
        return None

    def _submit_reduce(self,order):
        """Register this episode's reduce before submission can reenter callbacks."""
        if not hasattr(self,"current_reduce_ids"):self.current_reduce_ids=set()
        self.current_reduce_ids.add(str(order.client_order_id))
        self.submit_order(order)

    def _open_pair(self,gap,timestamp):
        if self.phase != "FLAT" or self.faulted or any(self._position(s) is not None or self._orders(s) for s in self.assets.values()):
            return
        getattr(self,"current_reduce_ids",set()).clear()
        self.phase, self.armed = "OPENING",False
        self.episode_sign = 1 if gap > 0 else -1
        self.entry_target_ratio = self.signal_target_ratio
        self.entry_beta = self.signal_beta
        self.entry_deadline = timestamp+self.config.entry_ttl_minutes*60_000_000_000
        self.opening_ids.clear()
        if getattr(self.config,"ratio_pair_mode",False):
            self.pair_origin_ns=timestamp
        self._dispatching = True
        try:
            fractions = hedge_fractions(self.config.order_fraction,self.entry_beta)
            for state,side,fraction in zip(self.assets.values(),pair_sides(gap),fractions):
                if self.phase != "OPENING":
                    break
                tick = float(state.instrument.price_increment)
                limit_price = rounded_passive_quote(state.mark,side,tick,self.config.entry_offset_bps,state.instrument.make_price)
                if limit_price is None:
                    self.faulted = True
                    self._close_pair()
                    break
                price = float(limit_price)
                qty = self._quantity(state,price,fraction) if self.config.use_frozen_hedge_ratio else self._quantity(state,price)
                if qty is None:
                    self._close_pair()
                    break
                state.target_qty,state.side = float(qty),side
                tags=None
                if getattr(self.config,"ratio_pair_mode",False):
                    state.entry_atr=state.prior_atr
                    tags=["paired_ratio_entry","pair_origin_ns:"+str(self.pair_origin_ns),"ratio_frozen_mean:"+str(self.open_ratio_mean),"ratio_frozen_scale:"+str(self.open_ratio_scale),"ratio_extreme:"+str(self.open_ratio_extreme),"ratio_direction:"+str(self.open_ratio_sign),"ratio_entry_atr:"+str(state.entry_atr),"own_reversal_atr:"+str(state.signal_reversal_score),"prior_ratio_traversals:"+str(self.ratio_episode.reference_traversals)]
                order = self.order_factory.limit(instrument_id=state.instrument_id,order_side=side,quantity=qty,price=limit_price,post_only=True,reduce_only=False,tags=tags)
                self.opening_ids.add(str(order.client_order_id))
                self.submit_order(order)
        finally:
            self._dispatching = False

    def _open_rotation(self,state,direction,timestamp):
        if self.phase != "FLAT" or self.faulted or any(self._position(s) is not None or self._orders(s) for s in self.assets.values()):
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        offset=0.0 if getattr(self.config,"screen_family","") or getattr(self.config,"coil_breakout_mode",False) or getattr(self.config,"pressure_pullback_mode",False) or (getattr(self.config,"auction_failure_mode",False) and getattr(self.config,"auction_tick_entry",False)) else self.config.entry_offset_bps
        quote = rounded_passive_quote(state.mark,side,float(state.instrument.price_increment),offset,state.instrument.make_price)
        if quote is None:
            self.faulted = True
            return
        if getattr(self.config,"pressure_pullback_mode",False) or getattr(self.config,"coil_breakout_mode",False) or getattr(self.config,"screen_family",""):
            episode=state.screen_episode if getattr(self.config,"screen_family","") else state.coil if getattr(self.config,"coil_breakout_mode",False) else state.pressure_episode
            ttl=self.config.screen_episode_ttl if getattr(self.config,"screen_family","") else self.config.coil_ttl_minutes if getattr(self.config,"coil_breakout_mode",False) else self.config.setup_ttl_minutes
            target=float(state.instrument.make_price(state.signal_target));stop=float(state.instrument.make_price(state.signal_stop))
            if episode is None or episode.atr<=0 or episode.context_ts>=episode.started or not 0<timestamp-episode.started<=ttl*60_000_000_000 or direction*(target-state.mark)<=0 or not structure_bracket_valid(float(quote),target,stop,direction,self.config.min_structure_reward_bps,self.config.min_structure_risk_bps) or direction*(target-float(quote))<1.25*direction*(float(quote)-stop):
                return
            state.entry_target,state.entry_stop=target,stop
        if getattr(self.config,"auction_failure_mode",False):
            episode=state.auction
            if episode is not None and getattr(self.config,"auction_quote_range_edge",False):
                # The failed boundary was observed before arming. One real quote
                # waits for a retouch, while remaining strictly non-crossing now.
                quote=state.instrument.make_price(min(float(quote),episode.low) if direction>0 else max(float(quote),episode.high))
            target=float(state.instrument.make_price(state.signal_target));stop=float(state.instrument.make_price(state.signal_stop))
            if episode is None or episode.atr<=0 or episode.context_ts>=episode.started or not 0<timestamp-episode.started<self.config.auction_ttl_minutes*60_000_000_000 or direction*(target-state.mark)<=0 or not structure_bracket_valid(float(quote),target,stop,direction,self.config.min_structure_reward_bps,self.config.min_structure_risk_bps) or direction*(target-float(quote))<self.config.auction_min_reward_risk*direction*(float(quote)-stop):
                return
            state.entry_target,state.entry_stop=target,stop
            state.entry_range_low,state.entry_range_high=episode.low,episode.high
        if getattr(self.config,"leader_pullback_mode",False):
            if getattr(self.config,"leader_volatility_stride",1)>1 and (leader_volatility(state,self.config,timestamp)<=0 or not 0<timestamp-state.signal_context_ts<=self.config.leader_volatility_stride*60_000_000_000):
                return
            stop=float(state.instrument.make_price(state.signal_stop))
            if direction*(float(quote)-stop)<max(float(quote)*self.config.min_structure_risk_bps/10000,float(state.instrument.price_increment)):
                return
            state.entry_stop,state.favorable_close=stop,state.mark
        if getattr(self.config,"use_structure_bracket",False):
            target = float(state.instrument.make_price(state.signal_target))
            stop = float(state.instrument.make_price(state.signal_stop))
            if not structure_bracket_valid(float(quote),target,stop,direction,self.config.min_structure_reward_bps,self.config.min_structure_risk_bps):
                return
            state.entry_target,state.entry_stop = target,stop
        elif getattr(self.config,"cross_impact_mode",False):
            target=float(state.instrument.make_price(state.signal_target))
            if direction*(target-float(quote))<float(quote)*self.config.min_forecast_bps/10000:
                return
            state.entry_target=target
        quantity = self._quantity(state,float(quote))
        if quantity is None:
            return
        getattr(self,"current_reduce_ids",set()).clear()
        self.phase,self.armed,self.active_id = "OPENING",False,state.instrument_id
        self.passive_exit_deadline=0
        self.auction_normal_exit_pending=False
        self.auction_normal_exit_ids=set()
        state.side,state.target_qty,state.entry_atr = side,float(quantity),state.atr
        if getattr(self.config,"leader_pullback_mode",False) or getattr(self.config,"pressure_pullback_mode",False) or getattr(self.config,"coil_breakout_mode",False) or getattr(self.config,"screen_family",""):
            state.entry_atr=state.signal_atr
        if getattr(self.config,"auction_failure_mode",False):
            state.entry_atr=state.signal_atr
        if getattr(self.config,"ratio_reversal_mode",False):
            state.entry_atr=state.prior_atr
            self.open_ratio_mean,self.open_ratio_extreme=self.ratio_episode.mean,self.ratio_episode.extreme
            self.open_ratio_sign=self.ratio_episode.sign
        self.entry_deadline = timestamp+self.config.entry_ttl_minutes*60_000_000_000
        if getattr(self.config,"auction_failure_mode",False):
            self.entry_deadline=min(self.entry_deadline,state.auction.started+self.config.auction_ttl_minutes*60_000_000_000)
        if getattr(self.config,"pressure_pullback_mode",False):
            self.entry_deadline=min(self.entry_deadline,state.pressure_episode.started+self.config.setup_ttl_minutes*60_000_000_000)
        if getattr(self.config,"coil_breakout_mode",False):
            self.entry_deadline=min(self.entry_deadline,state.coil.started+self.config.coil_ttl_minutes*60_000_000_000)
        if getattr(self.config,"screen_family",""):
            self.entry_deadline=min(self.entry_deadline,state.screen_episode.started+self.config.screen_episode_ttl*60_000_000_000)
        self.forecast_deadline=timestamp+self.config.forecast_horizon*60_000_000_000 if getattr(self.config,"cross_impact_mode",False) else 0
        self.opening_ids.clear()
        self._dispatching = True
        try:
            tags=["forecast_bps:"+str(round(state.forecast*10000,6)),"forecast_corr:"+str(round(state.forecast_correlation,6)),"forecast_horizon_min:"+str(self.config.forecast_horizon),"forecast_origin_ns:"+str(timestamp),"forecast_target:"+str(state.entry_target)] if getattr(self.config,"cross_impact_mode",False) else None
            if getattr(self.config,"leader_pullback_mode",False):
                tags=["leader_initial_stop:"+str(state.entry_stop),"leader_entry_atr:"+str(state.entry_atr),"leader_atr_context_ns:"+str(state.signal_context_ts),"leader_slow_return:"+str(state.leader_slow_return),"leader_score:"+str(state.leader_score)]
            if getattr(self.config,"auction_failure_mode",False):
                e=state.auction
                tags=["auction_arm_ns:"+str(e.started),"auction_low:"+str(e.low),"auction_high:"+str(e.high),"auction_target:"+str(state.entry_target),"auction_stop:"+str(state.entry_stop),"auction_atr:"+str(e.atr),"auction_reference_volume:"+str(e.volume_reference),"auction_excursion_volume:"+str(e.excursion_volume),"auction_efficiency:"+str(e.efficiency),"auction_prior_context_return:"+str(e.prior_context_return)]
            if getattr(self.config,"ratio_reversal_mode",False):
                tags=["ratio_frozen_mean:"+str(self.open_ratio_mean),"ratio_frozen_scale:"+str(self.ratio_episode.scale),"ratio_extreme:"+str(self.open_ratio_extreme),"ratio_direction:"+str(self.open_ratio_sign),"ratio_entry_atr:"+str(state.entry_atr),"ratio_reference_drift:"+str(self.ratio_episode.reference_drift),"own_reversal_atr:"+str(state.signal_reversal_score)]
            if getattr(self.config,"pressure_pullback_mode",False):
                e=state.pressure_episode
                tags=["pressure_arm_ns:"+str(e.started),"pressure_proxy:"+str(e.pressure),"pressure_vwap:"+str(e.mean),"pressure_target:"+str(state.entry_target),"pressure_stop:"+str(state.entry_stop),"pressure_atr:"+str(e.atr),"pressure_relative_return:"+str(e.relative_return)]
            if getattr(self.config,"coil_breakout_mode",False):
                e=state.coil
                tags=["coil_arm_ns:"+str(e.started),"coil_high:"+str(e.high),"coil_low:"+str(e.low),"coil_atr:"+str(e.atr),"coil_reference_volume:"+str(e.volume_reference),"coil_target:"+str(state.entry_target),"coil_stop:"+str(state.entry_stop)]
            if getattr(self.config,"screen_family",""):
                tags=["public_family:"+self.config.screen_family,"family_arm_ns:"+str(state.screen_episode.started),"family_value:"+str(state.screen.current),"family_target:"+str(state.entry_target),"family_stop:"+str(state.entry_stop),"family_atr:"+str(state.entry_atr)]
            order = self.order_factory.limit(instrument_id=state.instrument_id,order_side=side,quantity=quantity,price=quote,post_only=True,reduce_only=False,tags=tags)
            self.opening_ids.add(str(order.client_order_id))
            self.submit_order(order)
        finally:
            self._dispatching = False
        return True

    def _manage_rotation(self,timestamp):
        if self.phase == "CLOSING":
            self._close_pair()
            return
        if self.phase == "FLAT":
            if any(self._position(s) is not None or self._orders(s) for s in self.assets.values()):
                self.faulted = True
                self._close_pair()
            return
        if self.active_id not in self.assets:
            self.faulted = True
            self._close_pair()
            return
        state = self.assets[self.active_id]
        position = self._position(state)
        if getattr(self.config,"auction_failure_mode",False) or getattr(self.config,"pressure_pullback_mode",False) or getattr(self.config,"coil_breakout_mode",False) or getattr(self.config,"screen_family",""):
            direction=1 if state.side==OrderSide.BUY else -1
            range_invalid=(direction<0 and state.entry_range_high>0 and state.mark>state.entry_range_high) or (direction>0 and state.entry_range_low>0 and state.mark<state.entry_range_low)
            opening_invalid=self.phase=="OPENING" and (timestamp>=self.entry_deadline or (getattr(self.config,"auction_quote_range_edge",False) and range_invalid))
            reached=direction*(state.mark-state.entry_target)>=0
            if opening_invalid or (getattr(self.config,"auction_range_invalidation",False) and range_invalid) or direction*(state.mark-state.entry_stop)<=0 or (reached and self.phase=="OPENING"):
                self._close_pair()
                return
            if position is not None and (position.entry!=state.side or float(position.avg_px_open)<=0 or state.entry_atr<=0):
                self.faulted=True
                self._close_pair()
                return
            if self.phase=="OPENING":
                if position is not None and float(position.quantity)>=state.target_qty-1e-9:
                    self.phase,self.opened_at="OPEN",timestamp
                elif timestamp>=self.entry_deadline or (not self._dispatching and not self._orders(state)):
                    self._close_pair()
                return
            if position is None:
                self._close_pair()
                return
            if getattr(self,"auction_normal_exit_pending",False):
                self._advance_auction_exit(timestamp)
                return
            if reached or timestamp-self.opened_at>=self.config.max_hold_minutes*60_000_000_000:
                if getattr(self.config,"passive_auction_exit",False) and direction*(state.mark-float(position.avg_px_open))>0:
                    self.auction_normal_exit_pending=True
                    self.passive_exit_deadline=timestamp+60_000_000_000
                    self._advance_auction_exit(timestamp)
                else:
                    self._close_pair()
                return
            if not self._orders(state):
                quantity=state.instrument.make_qty(float(position.quantity),round_down=True)
                if float(quantity)<=0:
                    self._close_pair()
                    return
                RankReconvergenceBasket._submit_reduce(self,self.order_factory.limit(instrument_id=state.instrument_id,order_side=OrderSide.SELL if direction>0 else OrderSide.BUY,quantity=quantity,price=state.instrument.make_price(state.entry_target),post_only=True,reduce_only=True))
            return
        if getattr(self.config,"ratio_reversal_mode",False):
            a,b=self.assets.values()
            ratio=log(a.mark/b.mark)
            reclaimed=self.open_ratio_sign*(ratio-self.open_ratio_mean)<=0
            invalid_quote=self.open_ratio_sign*(ratio-self.open_ratio_extreme)>=0
            if self.phase=="OPENING" and (reclaimed or invalid_quote):
                self._close_pair()
                return
            if position is not None:
                entry=float(position.avg_px_open)
                if entry<=0 or position.entry!=state.side or state.entry_atr<=0:
                    self.faulted=True
                    self._close_pair()
                    return
                direction=1 if position.entry==OrderSide.BUY else -1
                if direction*(state.mark-entry)<=-max(self.config.stop_atr*state.entry_atr,entry*self.config.min_stop_bps/10000):
                    self._close_pair()
                    return
            if self.phase=="OPENING":
                if position is not None and float(position.quantity)>=state.target_qty-1e-9:
                    self.phase,self.opened_at="OPEN",timestamp
                elif timestamp>=self.entry_deadline or (not self._dispatching and not self._orders(state)):
                    self._close_pair()
                return
            if position is None:
                self._close_pair()
            elif self.passive_exit_deadline:
                if timestamp>=self.passive_exit_deadline:
                    self._close_pair()
            elif reclaimed or timestamp-self.opened_at>=self.config.max_hold_minutes*60_000_000_000:
                self._request_ratio_exit(state,position,timestamp)
            return
        if getattr(self.config,"leader_pullback_mode",False):
            direction=1 if state.side==OrderSide.BUY else -1
            if (self.phase=="OPENING" and not state.leader_eligible) or direction*(state.mark-state.entry_stop)<=0 or direction*state.leader_slow_return<=0:
                self._close_pair()
                return
            if position is not None:
                if position.entry!=state.side or float(position.avg_px_open)<=0:
                    self.faulted=True
                    self._close_pair()
                    return
                entry=float(position.avg_px_open)
                state.favorable_close=max(state.favorable_close,state.mark) if direction>0 else min(state.favorable_close,state.mark)
                if direction*(state.favorable_close-entry)>=state.entry_atr:
                    candidate=state.favorable_close-direction*self.config.leader_trail_atr*state.entry_atr
                    state.entry_stop=max(state.entry_stop,candidate) if direction>0 else min(state.entry_stop,candidate)
                if direction*(state.mark-state.entry_stop)<=0:
                    self._close_pair()
                    return
            if self.phase=="OPENING":
                if position is not None and float(position.quantity)>=state.target_qty-1e-9:
                    self.phase,self.opened_at="OPEN",timestamp
                elif timestamp>=self.entry_deadline or (not self._dispatching and not self._orders(state)):
                    self._close_pair()
                return
            if position is None or timestamp-self.opened_at>=self.config.max_hold_minutes*60_000_000_000:
                self._close_pair()
            return
        if self.phase == "OPENING" and getattr(self.config,"cross_impact_mode",False):
            sign=1 if state.side==OrderSide.BUY else -1
            stale=not state.forecast_valid or sign*state.forecast*10000<self.config.min_forecast_bps or abs(state.forecast_correlation)<self.config.min_forecast_correlation
            already_reached=sign*(state.mark-state.entry_target)>=0
            if stale or already_reached:
                self._close_pair()
                return
        if position is not None:
            entry = float(position.avg_px_open)
            if entry <= 0 or position.entry != state.side or state.entry_atr <= 0:
                self.faulted = True
                self._close_pair()
                return
            sign = 1 if position.entry == OrderSide.BUY else -1
            move = sign*(state.mark-entry)
            structure_failed = self.config.use_structure_bracket and sign*(state.mark-state.entry_stop) <= 0
            forecast_failed=getattr(self.config,"cross_impact_mode",False) and (not state.forecast_valid or sign*state.forecast<=self.config.min_forecast_bps*.25/10000)
            trend_failed=not getattr(self.config,"cross_impact_mode",False) and not getattr(self.config,"fade_rank_thrust",False) and sign*state.trend_return < 0
            if structure_failed or forecast_failed or move <= -max(self.config.stop_atr*state.entry_atr,entry*self.config.min_stop_bps/10000) or trend_failed:
                self._close_pair()
                return
        if self.phase == "OPENING":
            if position is not None and float(position.quantity) >= state.target_qty-1e-9:
                self.phase,self.opened_at = "OPEN",timestamp
            elif timestamp >= self.entry_deadline or (not self._dispatching and not self._orders(state)):
                self._close_pair()
            return
        if position is None or (getattr(self.config,"cross_impact_mode",False) and timestamp>=self.forecast_deadline) or timestamp-self.opened_at >= self.config.max_hold_minutes*60_000_000_000:
            self._close_pair()
            return
        if not self._orders(state):
            sign = 1 if position.entry == OrderSide.BUY else -1
            target = state.instrument.make_price(state.entry_target if self.config.use_structure_bracket or getattr(self.config,"cross_impact_mode",False) else float(position.avg_px_open)+sign*self.config.take_profit_atr*state.entry_atr)
            if sign*(state.mark-float(target)) >= 0:
                self._close_pair()
            else:
                RankReconvergenceBasket._submit_reduce(self,self.order_factory.limit(instrument_id=state.instrument_id,order_side=OrderSide.SELL if sign > 0 else OrderSide.BUY,quantity=state.instrument.make_qty(float(position.quantity),round_down=True),price=target,post_only=True,reduce_only=True))

    def _advance_auction_exit(self,timestamp):
        """A profitable normal exit gets at most one bar, including cancel ACK wait."""
        if not self.auction_normal_exit_pending or self.phase!="OPEN":
            return
        state=self.assets[self.active_id]
        position=self._position(state)
        direction=1 if state.side==OrderSide.BUY else -1
        if self.faulted or timestamp>=self.passive_exit_deadline or position is None or position.entry!=state.side or float(position.avg_px_open)<=0 or direction*(state.mark-state.entry_stop)<=0 or any(s is not state and (self._position(s) is not None or self._orders(s)) for s in self.assets.values()):
            self._close_pair()
            return
        orders=self._orders(state)
        if orders:
            if all(str(o.client_order_id) in self.auction_normal_exit_ids and o.is_reduce_only for o in orders):
                return
            for order in orders:
                key=str(order.client_order_id)
                if key not in self.cancel_requested:
                    self.cancel_requested.add(key)
                    self.cancel_order(order)
            return
        side=OrderSide.SELL if direction>0 else OrderSide.BUY
        price=rounded_passive_quote(state.mark,side,float(state.instrument.price_increment),0,state.instrument.make_price)
        quantity=state.instrument.make_qty(float(position.quantity),round_down=True)
        if price is None or float(quantity)<=0:
            self._close_pair()
            return
        order=self.order_factory.limit(instrument_id=state.instrument_id,order_side=side,quantity=quantity,price=price,post_only=True,reduce_only=True,tags=["bounded_auction_normal_exit"])
        self.auction_normal_exit_ids.add(str(order.client_order_id))
        RankReconvergenceBasket._submit_reduce(self,order)

    def _request_ratio_exit(self,state,position,timestamp):
        """One genuine reduce quote on a profitable normal exit, never a risk exit."""
        direction=1 if position.entry==OrderSide.BUY else -1
        if not self.config.passive_ratio_exit or direction*(state.mark-float(position.avg_px_open))<=0 or self._orders(state):
            self._close_pair()
            return
        side=OrderSide.SELL if direction>0 else OrderSide.BUY
        price=rounded_passive_quote(state.mark,side,float(state.instrument.price_increment),.1,state.instrument.make_price)
        if price is None:
            self._close_pair()
            return
        quantity=state.instrument.make_qty(float(position.quantity),round_down=True)
        if float(quantity)<=0:
            self._close_pair()
            return
        self.passive_exit_deadline=timestamp+60_000_000_000
        RankReconvergenceBasket._submit_reduce(self,self.order_factory.limit(instrument_id=state.instrument_id,order_side=side,quantity=quantity,price=price,post_only=True,reduce_only=True,tags=["bounded_ratio_normal_exit"]))

    def _manage_ratio_pair(self,timestamp):
        if self.phase=="CLOSING":
            self._close_pair()
            return
        if self.phase=="FLAT":
            if any(self._position(s) is not None or self._orders(s) for s in self.assets.values()):
                self.faulted=True
                self._close_pair()
            return
        a,b=self.assets.values()
        ratio=log(a.mark/b.mark)
        reclaimed=self.open_ratio_sign*(ratio-self.open_ratio_mean)<=0
        extended=self.open_ratio_sign*(ratio-self.open_ratio_extreme)>=self.config.ratio_stop_scale*self.open_ratio_scale
        positions=[(s,self._position(s)) for s in self.assets.values()]
        for state,position in positions:
            if position is None:
                continue
            entry=float(position.avg_px_open)
            if entry<=0 or state.entry_atr<=0 or position.entry!=state.side:
                self.faulted=True
                self._close_pair()
                return
            direction=1 if position.entry==OrderSide.BUY else -1
            if direction*(state.mark-entry)<=-max(self.config.stop_atr*state.entry_atr,entry*self.config.min_stop_bps/10000):
                self._close_pair()
                return
        if reclaimed or extended:
            self._close_pair()
            return
        if self.phase=="OPENING":
            complete=all(p is not None and float(p.quantity)>=s.target_qty-1e-9 and not self._orders(s) for s,p in positions)
            if complete:
                self.phase,self.opened_at="OPEN",timestamp
            elif timestamp>=self.entry_deadline or any(p is None and not self._orders(s) for s,p in positions):
                self._close_pair()
        elif any(p is None for _,p in positions) or timestamp-self.opened_at>=self.config.max_hold_minutes*60_000_000_000:
            self._close_pair()

    def _manage_pair(self,timestamp):
        if self.phase == "CLOSING":
            self._close_pair()
            return
        if self.phase in {"FLAT","WAITING"}:
            if any(self._position(s) is not None or self._orders(s) for s in self.assets.values()):
                self.faulted = True
                self._close_pair()
            return
        positions = [(s,self._position(s)) for s in self.assets.values()]
        pnl = gross = 0.0
        for state,position in positions:
            if position is None:
                continue
            entry = float(position.avg_px_open)
            if entry <= 0 or state.mark <= 0 or position.entry != state.side:
                self.faulted = True
                self._close_pair()
                return
            sign = 1 if position.entry == OrderSide.BUY else -1
            leg_return = sign*(state.mark/entry-1)
            if leg_return <= -self.config.leg_stop_pct/100:
                self._close_pair()
                return
            notional = float(position.quantity)*entry*float(state.instrument.multiplier)
            gross += notional
            pnl += notional*leg_return
        if gross > 0 and pnl/gross*10000 <= -self.config.pair_stop_bps:
            self._close_pair()
            return
        if self.phase == "OPENING":
            complete = all(p is not None and float(p.quantity) >= s.target_qty-1e-9 for s,p in positions)
            if complete:
                for state in self.assets.values():
                    self.cancel_all_orders(state.instrument_id)
                self.phase,self.opened_at = "OPEN",timestamp
            elif timestamp >= self.entry_deadline or any(p is None and not self._orders(s) for s,p in positions):
                self._close_pair()
        elif timestamp-self.opened_at >= self.config.max_hold_minutes*60_000_000_000:
            self._close_pair()

    def _close_pair(self):
        """Every stop/time/fault/shutdown drain uses actual post-only reductions."""
        self._close_maker_inventory()

    def _close_maker_inventory(self):
        """Latch exit; cancel/ACK stale quotes; reduce actual inventory with one maker order."""
        self.phase,self.armed="CLOSING",False
        if getattr(self,"_draining_close",False):
            self._drain_requested=True
            return
        self._draining_close=True
        if not hasattr(self,"cancel_requested"):self.cancel_requested=set()
        if not hasattr(self,"maker_reduce_ids"):self.maker_reduce_ids=set()
        if not hasattr(self,"maker_reduce_last"):self.maker_reduce_last={}
        if not hasattr(self,"maker_reduce_retry"):self.maker_reduce_retry={}
        if not hasattr(self,"maker_reduce_oversize"):self.maker_reduce_oversize={}
        now=self.clock.timestamp_ns()
        try:
            for _ in range(2):
                self._drain_requested=False
                valid_reduces=set()
                synchronized=all(s.last_ts==now for s in self.assets.values())
                for state in self.assets.values():
                    position=self._position(state);orders=self._orders(state)
                    for order in orders:
                        key=str(order.client_order_id)
                        known=key in self.maker_reduce_ids and getattr(order,"is_reduce_only",False) and getattr(order,"is_post_only",False)
                        quantity=float(position.quantity) if position is not None else 0
                        remaining=float(getattr(order,"leaves_qty",-1))
                        side=OrderSide.SELL if position is not None and position.entry==OrderSide.BUY else OrderSide.BUY
                        # An oversized residual exit may exceed the position; the venue caps its fill.
                        allowed=max(quantity,self.maker_reduce_oversize.get(key,0))
                        safe=known and getattr(order,"side",None)==side and len(orders)==1 and quantity>0 and 0<remaining<=allowed+1e-10
                        reprice=False
                        if safe and synchronized and now-self.maker_reduce_last.get(state.instrument_id,now)>=60_000_000_000 and state.instrument is not None and state.mark>0:
                            side=OrderSide.SELL if position.entry==OrderSide.BUY else OrderSide.BUY
                            desired=rounded_passive_quote(state.mark,side,float(state.instrument.price_increment),0,state.instrument.make_price)
                            reprice=desired is not None and abs(float(order.price)-float(desired))>=float(state.instrument.price_increment)*(1-1e-8)
                        if safe and not reprice and key not in self.cancel_requested:
                            valid_reduces.add(key)
                        if (not safe or reprice) and key not in self.cancel_requested and now>=self.maker_reduce_retry.get(state.instrument_id,0):
                            self.cancel_requested.add(key)
                            self.cancel_order(order)
                # Every cancellation across BOTH assets must resolve before any replacement.
                barrier=bool(self.cancel_requested) or any(str(o.client_order_id) not in valid_reduces for s in self.assets.values() for o in self._orders(s))
                if not barrier:
                    for state in self.assets.values():
                        position=self._position(state)
                        if not synchronized or position is None or self._orders(state) or now<self.maker_reduce_retry.get(state.instrument_id,0):
                            continue
                        if state.instrument is None or not isfinite(state.mark) or state.mark<=0 or position.entry not in (OrderSide.BUY,OrderSide.SELL):
                            self.faulted=True
                            continue
                        side=OrderSide.SELL if position.entry==OrderSide.BUY else OrderSide.BUY
                        price=rounded_passive_quote(state.mark,side,float(state.instrument.price_increment),0,state.instrument.make_price)
                        quantity=None if price is None else RankReconvergenceBasket._exit_quantity(self,state,position,float(price))
                        if quantity is None:
                            self.faulted=True
                            continue  # Unclosable residuals/unknown marks remain real unresolved exposure.
                        order=self.order_factory.limit(instrument_id=state.instrument_id,order_side=side,quantity=quantity,price=price,post_only=True,reduce_only=True,tags=["maker_only_actual_inventory_exit"])
                        if float(quantity)>float(position.quantity):
                            self.maker_reduce_oversize[str(order.client_order_id)]=float(quantity)
                        self.maker_reduce_ids.add(str(order.client_order_id))
                        self.maker_reduce_last[state.instrument_id]=now
                        RankReconvergenceBasket._submit_reduce(self,order)
                if not self.cancel_requested and not any(self._position(s) is not None or self._orders(s) for s in self.assets.values()):
                    self.phase,self.active_id="FLAT",None
                    self.maker_reduce_ids.clear()
                    self.maker_reduce_oversize.clear()
                if not self._drain_requested:break
        finally:
            self._draining_close=False

    def _maker_exit_retry(self,event):
        """No recursive rejection storm: retries need the next observed minute."""
        self.faulted=True
        self.phase,self.armed="CLOSING",False
        now=self.clock.timestamp_ns()
        order=self.cache.order(event.client_order_id)
        if not hasattr(self,"maker_reduce_retry"):self.maker_reduce_retry={}
        for state in self.assets.values():
            if order is None or state.instrument_id==order.instrument_id:
                self.maker_reduce_retry[state.instrument_id]=now+60_000_000_000
        getattr(self,"cancel_requested",set()).discard(str(event.client_order_id))
        self._close_pair()

    def on_order_filled(self,event):
        order = self.cache.order(event.client_order_id)
        if order is not None and float(getattr(order,"leaves_qty",1))<=0:
            getattr(self,"cancel_requested",set()).discard(str(event.client_order_id))
        if order is not None and order.is_reduce_only:
            if str(event.client_order_id) not in getattr(self,"current_reduce_ids",set()) or self.phase not in {"OPEN","CLOSING"} or not getattr(order,"is_post_only",False):
                self.faulted=True
            self._close_pair()
            return
        if order is None or str(event.client_order_id) not in self.opening_ids or self.phase not in {"OPENING","OPEN"}:
            self.faulted = True
            self._close_pair()

    def _opening_failure(self,event):
        if str(event.client_order_id) in self.opening_ids or getattr(self,"phase",None) == "CLOSING" or (getattr(self,"cache",None) is not None and (self.cache.order(event.client_order_id) is not None and self.cache.order(event.client_order_id).is_reduce_only)):
            self._close_pair()

    def on_order_rejected(self,event):
        if getattr(getattr(self,"config",None),"maker_only",False):self._maker_exit_retry(event)
        else:self._opening_failure(event)
    def on_order_denied(self,event):
        if getattr(getattr(self,"config",None),"maker_only",False):
            self._maker_exit_retry(event)
            return
        self.faulted = True
        self._close_pair()
    def on_order_expired(self,event):
        if getattr(getattr(self,"config",None),"maker_only",False):
            self._maker_exit_retry(event)
            return
        self.faulted = True
        self._close_pair()
    def on_order_canceled(self,event):
        getattr(self,"cancel_requested",set()).discard(str(event.client_order_id))
        if self.phase == "CLOSING":
            self._close_pair()
        elif self.phase=="OPEN" and getattr(self,"auction_normal_exit_pending",False):
            self._advance_auction_exit(self.clock.timestamp_ns())
        elif self.phase == "OPENING" and not self._dispatching:
            self._opening_failure(event)
    def on_order_cancel_rejected(self,event):
        if getattr(getattr(self,"config",None),"maker_only",False):
            order=self.cache.order(event.client_order_id)
            terminal_reduce=str(event.client_order_id) in getattr(self,"current_reduce_ids",set()) and order is not None and getattr(order,"is_reduce_only",False) and getattr(order,"is_post_only",False) and float(getattr(order,"leaves_qty",-1))==0 and not any(str(o.client_order_id)==str(event.client_order_id) for s in self.assets.values() for o in self._orders(s))
            if terminal_reduce:
                # A known full fill conclusively resolves a racing cancel, NOT an unknown ACK.
                getattr(self,"cancel_requested",set()).discard(str(event.client_order_id))
                if self.phase=="CLOSING":self._close_pair()
                return
            self._maker_exit_retry(event)
            return
        self.faulted = True
        self.phase,self.armed = "CLOSING",False
        getattr(self,"cancel_requested",set()).discard(str(event.client_order_id))

    def on_position_closed(self,event):
        self._close_pair()

    def on_stop(self):
        self.faulted = True
        self._close_pair()
        if getattr(getattr(self,"config",None),"cross_impact_mode",False):
            for state,model in zip(self.assets.values(),self.impact.calibrators):
                rows=list(model.samples)
                eligible=[(x,y) for x,y in rows if abs(x)*10000>=self.config.min_forecast_bps]
                n=len(rows)
                vx=model.sxx-model.sx*model.sx/n if n else 0
                vy=model.syy-model.sy*model.sy/n if n else 0
                covariance=model.sxy-model.sx*model.sy/n if n else 0
                info={"instrument":str(state.instrument_id),"matured_forecasts":n,"calibration_correlation":covariance/sqrt(vx*vy) if min(vx,vy)>0 else 0,"fee_clearing_raw_cohort":len(eligible),"mean_ex_ante_bps":sum(abs(x)*10000 for x,y in eligible)/len(eligible) if eligible else 0,"mean_signed_realized_horizon_bps":sum((1 if x>0 else -1)*y*10000 for x,y in eligible)/len(eligible) if eligible else 0}
                self.log.info("CROSS_IMPACT_CALIBRATION "+str(info))
        for state in self.assets.values(): self.unsubscribe_bars(state.bar_type)

    def on_reset(self):
        self.phase,self.faulted,self.armed = "FLAT",False,True
        self.episode_sign,self.last_evaluation_ts,self.entry_deadline,self.opened_at = 0,0,0,0
        self.opening_ids.clear()
        self._dispatching = False
        self._draining_close = self._drain_requested = False
        self.cancel_requested.clear()
        self.maker_reduce_ids.clear();self.maker_reduce_last.clear();self.maker_reduce_retry.clear()
        getattr(self,"maker_reduce_oversize",{}).clear();getattr(self,"unclosable_exits",{}).clear()
        getattr(self,"current_reduce_ids",set()).clear()
        self.active_id = None
        self.impact=MatureCrossImpact(self.config.forecast_horizon,self.config.forecast_lookback,self.config.forecast_min_observations,self.config.calibration_min_observations,self.config.calibrate_forecasts,self.config.min_forecast_correlation)
        self.forecast_deadline=0
        self.ratio_episode=FrozenRatioReversal(self.config)
        self.open_ratio_mean=self.open_ratio_extreme=0.0
        self.open_ratio_scale=0.0
        self.open_ratio_sign=0
        self.passive_exit_deadline=0
        self.auction_normal_exit_pending=False
        self.auction_normal_exit_ids.clear()
        self.open_ratio_started=0
        self.pair_origin_ns=0
        self.price_history.clear()
        self.signal_target_ratio = self.entry_target_ratio = 0.0
        self.signal_beta = self.setup_beta = self.entry_beta = 1.0
        self.setup_sign,self.setup_ratio,self.setup_target,self.setup_started,self.setup_deadline = 0,0.0,0.0,0,0
        for state in self.assets.values():
            state.closes.clear();state.returns.clear();state.prior_returns=()
            state.last_ts,state.mark,state.rank,state.ready,state.target_qty,state.side = 0,0,.5,False,0,None
            state.last_live_ts = 0
            state.previous_rank,state.atr,state.trend_return = .5,0,0
            state.setup_side,state.setup_started,state.setup_extreme,state.entry_atr = 0,0,0,0
            state.setup_impulse = 0
            state.setup_origin = 0
            state.signal_target,state.signal_stop,state.entry_target,state.entry_stop = 0,0,0,0
            state.entry_range_low,state.entry_range_high=0,0
            state.forecast,state.forecast_valid,state.forecast_armed,state.forecast_sign=0,False,True,0
            state.forecast_correlation=0
            state.forecasts.clear()
            state.prior_atr,state.bar_low,state.previous_close=0,0,0
            state.leader_eligible,state.leader_slow_return,state.leader_armed=False,0,True
            state.favorable_close=0
            state.leader_score=0
            state.signal_reversal_score=0
            state.slow_context=None
            state.signal_atr,state.signal_context_ts=0,0
            state.bar_high,state.previous_low=0,0
            state.highs.clear();state.lows.clear();state.volumes.clear()
            state.bar_volume=0;state.auction=None;state.pressure_episode=None;state.pressure_relative_return=0;state.coil=None
            state.screen=None;state.screen_episode=None
