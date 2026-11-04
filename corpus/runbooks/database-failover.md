<!-- SYNTHETIC DOCUMENT: Mossgrove Lantern Works is a fictional company. -->
# Runbook: Database Failover

Use this runbook when the primary orders database is unhealthy. The orders database is a single primary with two replicas.

## Symptoms

The `orders-db-primary-down` alert fires, or checkout logs show repeated connection timeouts. Confirm with `lanternctl db status` before you act, because a network blip can raise a false alarm.

## Check Replica Lag

Run `lanternctl db replicas` and read the lag column. Pick the replica with the lowest lag. Do not promote a replica that is more than 60 seconds behind without approval from the incident commander, because recent orders would be lost.

## Promote the Replica

Run `lanternctl db promote <replica>`. Promotion normally finishes in under 2 minutes. Fence the old primary with `lanternctl db fence` so that it cannot accept writes.

## Repoint the Application

Update the `orders-db` connection alias with `lanternctl alias set`. Application servers pick up the new alias within 60 seconds and no restart is needed.

## Failing Back

Rebuild the old primary as a replica from the latest snapshot. Wait 24 hours of stable operation before any planned failback. Schedule it in a low-traffic window and never during the November peak.
