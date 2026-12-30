"""Renew the stored Kaggle login if it ends within 30 minutes.

The Kaggle tool (2.2.6) renews it only 30 minutes after it has ended, so every command
fails for that half hour. This calls the tool's own renewal earlier. Prints no secret.
"""

from datetime import datetime, timedelta, timezone

from kagglesdk import KaggleClient, KaggleCredentials

login = KaggleCredentials.load(KaggleClient())
if login and login._access_token_expiration < datetime.now(timezone.utc) + timedelta(minutes=30):
    login.refresh_access_token()
    print("Kaggle login renewed")
