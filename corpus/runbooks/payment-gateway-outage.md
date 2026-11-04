<!-- SYNTHETIC DOCUMENT: Mossgrove Lantern Works is a fictional company. -->
# Runbook: Payment Gateway Outage

Use this runbook when the primary card processor is failing. Mossgrove uses Tarnfield Pay as primary and Copperleaf Clearing as standby; both names are fictional.

## Detection

The `payments-auth-failure` alert fires when more than 10 percent of authorizations fail for 3 minutes. Check the processor status page and test with the synthetic checkout job before declaring an outage.

## Switch to the Standby Processor

Set the routing flag with `lanternctl payments route copperleaf`. Cutover takes effect for new checkouts within 1 minute. Only the on-call engineer or the incident commander may flip this flag.

## Queued Orders

While both processors are down, the store accepts orders in pay-later mode for up to 4 hours. Orders held in this queue do not ship until payment clears. After 4 hours, pay-later mode closes and checkout shows a maintenance page.

## Reconciliation

After recovery, Finance runs the settlement report for the outage window on the next business day. Duplicate charges are refunded automatically within 48 hours.

## Customer Messaging

Post a banner on the store once the outage lasts 10 minutes. Support uses macro `PAY-OUTAGE`. Do not name the processor in customer-facing text.
