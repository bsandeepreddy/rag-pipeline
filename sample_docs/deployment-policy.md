# Deployment Policy

## Approval Requirements

All production deployments require two approvals before merge: one from a
member of the owning team, and one from a member of the Platform team. Hotfix
deployments for Severity 1 incidents may proceed with a single approval from
an on-call engineer, provided a retroactive second review is completed within
24 hours.

## Deployment Windows

Standard deployments are permitted Monday through Thursday, 9am-4pm in the
team's local timezone. Deployments are blocked on Fridays and the day before
a public holiday, except for Severity 1 hotfixes. Deployments outside the
standard window require sign-off from the on-call engineering manager.

## Rollback Procedure

Every deployment must have a tested rollback path documented in the pull
request before merge. If a deployment causes an error-rate increase of more
than 2% above baseline within 15 minutes, the on-call engineer must roll back
immediately rather than attempting a forward fix, and open an incident
retrospective within one business day.

## Canary Releases

Services with more than 1,000 requests per minute must deploy via canary:
5% of traffic for 10 minutes, then 25% for 10 minutes, then 100%, with
automated rollback if error rate or p99 latency regresses by more than 10%
at any stage.
