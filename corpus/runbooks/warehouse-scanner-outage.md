<!-- SYNTHETIC DOCUMENT: Mossgrove Lantern Works is a fictional company. -->
# Runbook: Warehouse Scanner Outage

Use this runbook when the handheld barcode devices in the warehouse stop working.

## First Checks

Check whether the failure affects one aisle or the whole building. A single aisle usually points to a wireless access point. Reboot that access point from the network console before you touch the handhelds.

## Restarting Handhelds

Hold the power and trigger buttons together for 10 seconds. The device reconnects on its own within 2 minutes. Spare units are stored in the cage beside dock 4.

## Paper Pick Lists

If the outage lasts longer than 20 minutes, the shift lead prints paper pick lists from the warehouse office terminal. Pickers initial each line and hand completed sheets to the shift lead.

## Re-Sync After Recovery

Enter paper sheets through the batch entry screen before new scanning begins. A second person checks each batch. Inventory counts stay frozen for the affected aisles until the batch is posted.

## Shipping Cutoff

Carrier collection stays at 17:00 regardless of an outage. Orders that miss that collection go out the following day, and support is told through the `#warehouse-status` channel.
