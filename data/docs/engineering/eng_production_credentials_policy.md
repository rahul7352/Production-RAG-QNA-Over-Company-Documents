---
doc_id: eng_production_credentials_policy
title: Production Credentials Policy
department: Engineering
sensitivity: restricted
allowed_roles: [engineering, exec]
last_updated: 2026-09-14
---

# Production Credentials Policy

## Storage
Production secrets are stored in the vault and never in code.

## Rotation
Production secrets must be rotated every 90 days.
