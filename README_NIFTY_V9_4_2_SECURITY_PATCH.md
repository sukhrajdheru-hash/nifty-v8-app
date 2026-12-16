# NIFTY V9.4.2 — First Security Patch

Based on the uploaded `NIFTY_V9_4_1_PRO_Desk.ipynb` and its embedded app source.

## Included changes
1. Removed the Upstox access token from the chart iframe payload.
2. Removed direct browser-to-Upstox REST polling that used the token.
3. Changed OAuth callback handling to fail closed when state is missing or mismatched,
   consume the state once, and avoid displaying the authorization code.
4. Blocked the recommended paper-trade action when estimated one-lot risk exceeds
   the configured risk budget. The configured budget is passed unchanged.
5. Updated the app version string to `9.4.2-SECURITY-PATCH`.
6. Updated the notebook's embedded app source so Cell 3 does not restore the old code.
7. Changed Cell 4 to local-only launch; public tunnel launch is removed and default
   Streamlit CORS/XSRF protections remain enabled.

## Validation performed
- Python syntax compilation of the patched `app.py`: passed.
- Static checks for removed browser token references: passed.
- Static check for risk-budget escalation bypass: passed.
- Notebook checks for patched embedded app and local-only launcher: passed.

These checks are not a live Upstox test, a penetration test, a Streamlit deployment test,
or a strategy profitability validation.

## Important limitation
The chart now displays a server-supplied snapshot. This patch deliberately removes the
browser's direct Upstox polling, but it does not yet implement a complete server-side
live chart streaming proxy. The notebook's public tunnel launch is disabled for safety.
Do not treat this package as production-ready or use it for real orders.

## Apply manually to GitHub
The connected GitHub integration currently has read access but returned HTTP 403 when
creating a branch. No GitHub files have been changed by this chat.

1. Open https://github.com/sukhrajdheru-hash/nifty-v8-app
2. Create a new branch named `security/v9.4.2-hardening`.
3. Replace `app.py` on that branch with the included `app.py`.
4. Upload the included `NIFTY_V9_4_2_SECURITY_PATCH_NOTEBOOK.ipynb` as a new file
   (or replace the existing notebook only after saving a backup).
5. Commit the changes on the new branch. Do not overwrite `main` directly.
6. Keep the public app offline until owner authentication, session controls, and the
   server-side live-data design have been implemented and tested.

## SHA-256 of included app.py
`8c108f1b98fe646ac9c0ebfc7aa88ad0c587e42fd4c9ce7aa3a4aee6492e4d75`
