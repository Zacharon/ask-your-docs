<!-- SYNTHETIC DOCUMENT: Mossgrove Lantern Works is a fictional company. -->
# Runbook: TLS Certificate Rotation

Use this runbook when a certificate for a public or internal endpoint nears the end of its life.

## Expiry Alerts

The monitoring system warns at 30 days and pages on-call at 7 days before a certificate lapses. Public store certificates renew by themselves; internal ones issued by the private authority do not.

## Issue a New Certificate

Run `lanternctl cert issue --host <name>`. Private keys are generated on the host and never leave it. Requests for wildcard certificates need approval from the Security team.

## Roll Out

Install the new certificate on one load balancer first and watch for handshake errors for 15 minutes. Then install it on the remaining load balancers one at a time.

## Verify

Run `lanternctl cert check --host <name>` from outside the network. Confirm the new expiry date and the full chain. Close the alert only after this check passes.

## Emergency Revocation

If a private key is suspected to be exposed, treat it as a SEV1. Revoke the certificate and issue a new one within 1 hour.
