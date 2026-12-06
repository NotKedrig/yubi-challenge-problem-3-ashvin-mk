# Assumptions about the (unseen) tournament spec

Status: all UNCONFIRMED until the spec is pasted. Nothing here is a fact.

| # | Area | Assumption | Status | Impact if wrong |
|---|------|-----------|--------|-----------------|
| 1 | Protocol | Some message stream gives book snapshots and/or deltas, public trades, own fills, acks/rejects | UNCONFIRMED | Adapter only; core types may need new events |
| 2 | Transport | Unknown (TCP/WebSocket/FIX/in-process Python callback) | UNCONFIRMED | Adapter only |
| 3 | Prices | Discrete tick size; representable as ints | UNCONFIRMED | Types layer |
| 4 | Quantity | Discrete lot size; ints | UNCONFIRMED | Types layer |
| 5 | Order ops | Place, cancel; replace may be native or cancel+place | UNCONFIRMED | Quote refresh logic, queue priority |
| 6 | Client IDs | We choose unique client order IDs | UNCONFIRMED | Order lifecycle tracker |
| 7 | Time-in-force | GTC and IOC exist; post-only may not | UNCONFIRMED | Taking arms, self-cross protection |
| 8 | Matching | Price-time priority | UNCONFIRMED | Queue-position modeling |
| 9 | Self-trade | Venue may or may not prevent self-matches; we prevent them ourselves | UNCONFIRMED | Invariant test stays either way |
| 10 | Fees | Maker/taker fee or rebate, possibly zero | UNCONFIRMED | Spread floor, all edge math |
| 11 | Limits | Hard position limit per instrument; breach penalty unknown | UNCONFIRMED | Risk layer |
| 12 | Rate limits | Max messages/sec; penalty unknown | UNCONFIRMED | Refresh cadence, token bucket |
| 13 | Latency | Round trip unknown; fills may arrive after we cancel | UNCONFIRMED | Stale-quote and phantom-fill handling |
| 14 | Instruments | One or several; correlated or not | UNCONFIRMED | Whether cross-instrument hedging is possible |
| 15 | Scoring | PnL, risk-adjusted PnL, or PnL with penalties | UNCONFIRMED | Objective for every arm |
| 16 | Mark price | Final inventory marked to mid, last, or a hidden fair value | UNCONFIRMED | End-of-session flatten policy |
| 17 | Session | Fixed length; known or unknown end | UNCONFIRMED | Terminal inventory policy |
| 18 | Visibility | Rival orders visible with participant IDs, or anonymous L2 only | UNCONFIRMED | Whether opponent modeling is per-agent or aggregate |
| 19 | Rival fills | Whether we see trade counterparties | UNCONFIRMED | Same |
| 20 | Determinism | Sample data replayable with a seed | UNCONFIRMED | Test strategy |
| 21 | Rules | Spoofing/layering prohibited; cancel-to-fill ratio limits may exist | UNCONFIRMED | Quote policy |

## Design consequences already taken

- Integer ticks/lots internally (#3, #4).
- Strategy sees only abstract events; replace is an action the adapter may
  downgrade to cancel+place (#5).
- Own-position and cash accounting derives from `OwnFill.fill_id`, deduped (#9, double-fill invariant).
- Adapter-supplied fee sign convention: positive = we pay (#10).
