# Polymarket US API boundary

This repository uses the **Polymarket US** product. Polymarket US and the
international Polymarket product are separate products with separate accounts,
credentials, and API surfaces.

## Verified capabilities

The official Polymarket US Python SDK documents these authenticated surfaces:

- event and market discovery;
- order book and BBO reads;
- individual order create, preview, list, retrieve, modify, cancel, and
  cancel-all operations;
- position, activity, balance, and WebSocket access.

The current public US SDK documentation does **not** expose a Combo, bundle,
RFQ, or atomic multi-leg order method. The absence of a documented US endpoint
means the bot must treat native US combo trading as unsupported.

## Public gateway reads

Observed on `gateway.polymarket.us` on 2026-12-02.

- **Bulk top-of-book:** `GET /v1/markets` with a repeated `slug=` parameter and `limit=N`
  (400 markets in 0.7 s). Without `limit` it silently returns 20 rows. `slugs=` (plural) is ignored
  and returns 20 unrelated rows. Rows carry `bestBidQuote`/`bestAskQuote` (`{value, currency}`),
  `feeCoefficient`, `active`, `closed`, `ep3Status` and `status`, but no sizes and no
  `transactTime`, and the response is `cache-control: max-age=30`.
  `PolymarketUSClient.top_of_book` reads it in chunks of 100. It is display and paper top-of-book
  only: never an executable capture row or an order gate.
- **Throttling:** Cloudflare was observed sending `Retry-After: 5` on 429. The client waits that long
  (capped at 10 s) before retrying, and a 429 that survives the retries hands the value to the
  capture pacer.

## Combo boundary

The international product documents Combos for supported sports markets and
provides a separate RFQ client. That client is not a Polymarket US client.
Installing the optional `combo-international` dependency does not add combo
support to a US account.

The repository enforces this boundary in
`model_prediction.portfolio.polymarket_combos`: when
`POLYMARKET_PLATFORM=us`, combo-client creation fails closed with an explicit
unsupported-platform error.

Do not emulate a combo by submitting separate US legs from the Auto-Buyer.
Separate orders can fill unevenly, leave unwanted exposure, or fail to fill
one leg after another has executed. Such a strategy would require a distinct
paper-tested execution and unwind design and would still not be a native
combo.

## Credentials

Create Polymarket US API credentials through the
[Polymarket US Developer portal](https://polymarket.us/developer). These are
the credentials used by the US SDK:

```text
POLYMARKET_KEY_ID
POLYMARKET_SECRET_KEY
```

Builder API credentials are not a substitute for US API credentials. If US
combo support is needed, ask Polymarket US support whether a private or partner
endpoint exists; do not infer support from international documentation.

## Sources checked

- [Polymarket US Developer portal](https://polymarket.us/developer)
- [Official Polymarket US Python SDK](https://github.com/Polymarket/polymarket-us-python)
- [International Combo documentation](https://help.polymarket.com/en/articles/15458600-what-are-combos)
