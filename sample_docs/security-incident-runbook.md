# Security Incident Response Runbook

## Severity Levels

Sev1: confirmed data exfiltration, active unauthorized access to production
systems, or customer data exposure. Sev2: suspected but unconfirmed breach,
or a vulnerability actively being exploited without confirmed data loss.
Sev3: a discovered vulnerability with no evidence of exploitation.

## Initial Response

Upon detecting a suspected Sev1 or Sev2 incident, the discovering engineer
must page the Security on-call rotation immediately via PagerDuty and must
not attempt to independently remediate, patch, or take the affected system
offline before Security has been engaged, except to prevent imminent and
ongoing data loss.

## Containment

Security on-call leads containment decisions. Common containment actions
include revoking affected credentials, isolating the affected host or
network segment, and disabling the affected service's external endpoints.
All containment actions must be logged in the incident ticket with a
timestamp before being executed, not after.

## Communication

Customer-facing communication about a security incident may only be issued
by the Communications team in coordination with Legal, after Security has
confirmed the scope of impact. Engineers must not discuss a suspected
incident outside the incident response channel, including on public status
pages or social media, until Communications has approved external messaging.

## Post-Incident

A blameless post-incident review is required for every Sev1 and Sev2 within
five business days of resolution, documenting root cause, timeline, and
remediation items with owners and due dates.
