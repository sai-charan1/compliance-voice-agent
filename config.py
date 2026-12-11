"""Deployment settings. The agent is brand-neutral: set COMPANY_NAME to your own company."""

import os

COMPANY = os.getenv("COMPANY_NAME", "Acme Pay").strip() or "Acme Pay"
