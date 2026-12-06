"""Deterministic match loop: venue + latency + flow + agents + truth accounting."""
from __future__ import annotations

import hashlib
import heapq
from dataclasses import dataclass, field

import numpy as np

from mm.core.book_view import BookView
from mm.core.interfaces import Strategy
from mm.core.types import BookSnapshot, Level, Side, Tick
from mm.sim.exchange import INSTRUMENT, Exchange, ExchangeConfig
from mm.sim.flow import FlowGenerator, FlowParams
from mm.sim.process import ProcessParams, generate_path

MS = 1_000_000


@dataclass(frozen=True, slots=True)
class LatencyConfig:
    order_ns: int = 2 * MS     # agent -> venue
    ack_ns: int = 2 * MS       # venue -> agent (acks, fills)
    md_ns: int = 1 * MS        # venue -> agent (market data)
    jitter_ns: int = 1 * MS    # uniform [0, jitter] added per message


@dataclass(frozen=True, slots=True)
class MatchConfig:
    n_steps: int = 20_000
    dt_ns: int = 10 * MS
    latency: LatencyConfig = field(default_factory=LatencyConfig)
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    process: ProcessParams = field(default_factory=ProcessParams)
    flow: FlowParams = field(default_factory=FlowParams)

    @staticmethod
    def sample(rng: np.random.Generator, n_steps: int = 20_000) -> "MatchConfig":
        lat = LatencyConfig(order_ns=int(rng.integers(0, 6)) * MS,
                            ack_ns=int(rng.integers(0, 6)) * MS,
                            md_ns=int(rng.integers(0, 4)) * MS,
                            jitter_ns=int(rng.integers(0, 3)) * MS)
        ex = ExchangeConfig(maker_fee=0, taker_fee=int(rng.integers(0, 2)))
        proc = ProcessParams.sample(rng)
        return MatchConfig(n_steps=n_steps, latency=lat, exchange=ex, process=proc,
                           flow=FlowParams.sample(rng))


@dataclass(slots=True)
class AgentRecord:
    fills: list = field(default_factory=list)   # (step, ts, side, price, qty, fee, is_maker)
    cash: int = 0                               # exact, ticks*lots
    pos: int = 0
    fees: int = 0
    equity2: np.ndarray | None = None           # 2*(cash+pos*mid), exact ints
    pos_series: np.ndarray | None = None
    quote_up: int = 0                           # steps with live bid and ask
    msgs: int = 0
    fills_n: int = 0


@dataclass(slots=True)
class MatchResult:
    mid2: np.ndarray                     # 2*mid per step (int64)
    agents: dict[str, AgentRecord]
    n_trades: int
    digest: str
    exchange: Exchange


class Match:
    def __init__(self, cfg: MatchConfig, agents: dict[str, Strategy], seed: int,
                 tap=None) -> None:
        """tap(kind, ts, payload): optional observer for evaluation. kinds: 'md' (public
        market-data event, broadcast), 'add'/'cancel' (attributed order events), 'trade'
        (attributed trade), 'step' (ts, mid2, best_bid, best_ask). Strategies never see it."""
        self.tap = tap
        self.cfg, self.agents = cfg, agents
        ss = np.random.SeedSequence(seed)
        r_path, r_flow, r_lat = (np.random.default_rng(s) for s in ss.spawn(3))
        self.rng_lat = r_lat
        self.path = generate_path(r_path, cfg.n_steps, cfg.process)
        self.ex = Exchange(cfg.exchange)
        self.flow = FlowGenerator(r_flow, cfg.flow, self.path, cfg.process.dt_s,
                                  cfg.exchange.lot_size, cfg.exchange.price_step)
        self._heap: list = []
        self._seq = 0
        self._last_deliver: dict[tuple[str, str], int] = {}
        self.view = BookView()   # truth view for flow generators
        self.rec = {n: AgentRecord() for n in agents}
        self.step = 0

    # ---- scheduling ----
    def _push(self, t: int, kind: int, payload) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, kind, payload))

    def _lat(self, base: int) -> int:
        j = self.cfg.latency.jitter_ns
        return base + (int(self.rng_lat.integers(0, j + 1)) if j else 0)

    def _route(self, outs: list, ts: int) -> None:
        lat = self.cfg.latency
        for to, ch, ev in outs:
            self.view.apply(ev)
            if self.tap is not None and to is None:
                self.tap("md", ts, ev)
            targets = self.agents.keys() if to is None else ([to] if to in self.agents else [])
            for a in targets:
                t = ts + self._lat(lat.md_ns if ch == "md" else lat.ack_ns)
                t = max(t, self._last_deliver.get((a, ch), 0))   # per-channel FIFO
                self._last_deliver[(a, ch)] = t
                self._push(t, 1, (a, ev))

    def _execute(self, owner: str, action, ts: int) -> None:
        n_before = len(self.ex.fill_log)
        n_tape = len(self.ex.tape)
        outs = self.ex.handle(owner, action, ts)
        if self.tap is not None:
            self._tap_attributed(owner, action, outs, ts, n_tape)
        for rec_ts, who, cid, fid, side, price, qty, fee, is_maker in self.ex.fill_log[n_before:]:
            r = self.rec.get(who)
            if r is not None:
                s = side.value
                r.cash += -s * price * qty - fee
                r.pos += s * qty
                r.fees += fee
                r.fills_n += 1
                r.fills.append((self.step, rec_ts, s, price, qty, fee, is_maker))
        self._route(outs, ts)

    def _tap_attributed(self, owner, action, outs, ts, n_tape) -> None:
        from mm.core.types import CancelAck, OrderAck, PlaceOrder, ReplaceOrder
        for to, ch, ev in outs:
            if to != owner:
                continue
            if isinstance(ev, CancelAck) and not (isinstance(action, PlaceOrder)):
                self.tap("cancel", ts, (owner, ev.client_order_id))
            elif isinstance(ev, OrderAck) and isinstance(action, (PlaceOrder, ReplaceOrder)):
                cid = ev.client_order_id
                oid = self.ex._oid_of.get((owner, cid))
                o = self.ex.book.orders.get(oid) if oid is not None else None
                if o is not None:
                    self.tap("add", ts, (owner, cid, o.side, o.price, o.qty))
        for t in self.ex.tape[n_tape:]:
            self.tap("trade", ts, t)

    def _drain(self, upto: int) -> None:
        while self._heap and self._heap[0][0] <= upto:
            t, _, kind, payload = heapq.heappop(self._heap)
            if kind == 0:                      # action arrives at venue
                owner, action = payload
                self._execute(owner, action, t)
            else:                              # event delivered to agent
                name, ev = payload
                for act in self.agents[name].on_event(ev):
                    self._push(t + self._lat(self.cfg.latency.order_ns), 0, (name, act))

    # ---- main loop ----
    def run(self) -> MatchResult:
        cfg = self.cfg
        n = cfg.n_steps
        mid2 = np.zeros(n, dtype=np.int64)
        for r in self.rec.values():
            r.equity2 = np.zeros(n, dtype=np.int64)
            r.pos_series = np.zeros(n, dtype=np.int64)
        for owner, act in self.flow.seed_book(self.path.fundamental[0]):
            self._execute(owner, act, 0)
        snap = self._snapshot(0)
        for name in self.agents:
            self._push(0, 1, (name, snap))
        last_mid2 = int(round(2 * self.path.fundamental[0]))
        for i in range(n):
            self.step = i
            ts = i * cfg.dt_ns
            self._drain(ts)
            for owner, act in self.flow.step_actions(i, self.view):
                self._execute(owner, act, ts)
            self._drain(ts)
            for name in self.agents:
                self._push(ts, 1, (name, Tick(ts)))
            self._drain(ts)
            m = self.view.mid2()
            if m is not None:
                last_mid2 = m
            mid2[i] = last_mid2
            if self.tap is not None:
                self.tap("step", ts, (last_mid2, self.ex.book.best_bid(), self.ex.book.best_ask()))
            owners_up: dict[str, int] = {}
            for o in self.ex.book.orders.values():
                if o.owner in self.rec:
                    owners_up[o.owner] = owners_up.get(o.owner, 0) | (1 if o.side is Side.BUY else 2)
            for name, r in self.rec.items():
                r.equity2[i] = 2 * r.cash + r.pos * last_mid2
                r.pos_series[i] = r.pos
                if owners_up.get(name, 0) == 3:
                    r.quote_up += 1
        for name, r in self.rec.items():
            r.msgs = self.ex.msg_counts.get(name, 0)
        return MatchResult(mid2, self.rec, len(self.ex.tape), self._digest(mid2), self.ex)

    def _snapshot(self, ts: int) -> BookSnapshot:
        b = self.ex.book
        bids = tuple(Level(p, b.bid_qty[p]) for p in sorted(b.bid_qty, reverse=True))
        asks = tuple(Level(p, b.ask_qty[p]) for p in sorted(b.ask_qty))
        self.view.apply(BookSnapshot(ts, INSTRUMENT, bids, asks))
        return BookSnapshot(ts, INSTRUMENT, bids, asks)

    def _digest(self, mid2: np.ndarray) -> str:
        h = hashlib.sha256()
        for t in self.ex.tape:
            h.update(repr(t).encode())
        h.update(mid2.tobytes())
        for name in sorted(self.rec):
            h.update(name.encode())
            h.update(self.rec[name].equity2.tobytes())
        return h.hexdigest()
