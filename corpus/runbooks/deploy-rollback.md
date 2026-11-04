<!-- SYNTHETIC DOCUMENT: Mossgrove Lantern Works is a fictional company. -->
# Runbook: Deploy Rollback

Use this runbook when a release of the store application makes things worse.

## When to Roll Back

Roll back if the checkout error rate stays above 2 percent for 5 minutes after a deploy. Do not try to fix forward during a SEV1. The on-call engineer can make this call without asking anyone.

## Rollback Steps

Run `shipit rollback store --to previous`. The command drains traffic from new instances and restores the last healthy build. It usually takes about 4 minutes.

## Database Migrations

Migrations must be backward compatible for one release, so the previous build can still run. Never reverse a migration during a rollback without a database engineer on the call. Destructive column drops ship in a separate later release.

## Feature Flags

Prefer turning off a flag over rolling back when the fault is confined to one feature. Flag changes propagate in about 30 seconds. Record the flag change in the incident channel.

## Deploy Freeze

No production deploys happen from the Friday before Thanksgiving through the first Monday in December. Exceptions need sign-off from the head of Engineering. Security patches for actively exploited flaws are always allowed.
