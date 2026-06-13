import dotenv
import os
import requests
from datetime import datetime, timedelta

dotenv.load_dotenv()

class TokenManager:
    def __init__(self):
        self.client_id = os.getenv("OPENSKY_CLIENT_ID")
        self.client_secret = os.getenv("OPENSKY_CLIENT_SECRET")
        self.token = None
        self.expires_at = None
    
    def get_token(self):
        """ Retrun a valid token, refreshing it if necessary. """
        if self.token and self.expires_at and datetime.now() < self.expires_at:
            return self.token
        return self._refresh_token()
    
    def _refresh_token(self):
        """ Fetch a new token from the OpenSky API. """
        r = requests.post(
            os.getenv("TOKEN_URL"),
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret
            }
        )
        r.raise_for_status()
        data = r.json()
        self.token = data["access_token"]
        expires_in = data.get("expires_in", 1800)
        self.expires_at = datetime.now() + timedelta(seconds=expires_in - 30)  # Refresh 30 seconds before expiry
        return self.token
    
    def headers(self):
        """Return request headers with a valid Bearer token."""
        return {"Authorization": f"Bearer {self.get_token()}"}


class OpenSkyClient:
    def __init__(self, token_manager):
        self.token_manager = token_manager
    
    def get_states(self):
        """ Example method to fetch states from the OpenSky API. """
        response = requests.get(
            "https://opensky-network.org/api/states/all",
            headers=self.token_manager.headers(),
        )
        response.raise_for_status()
        return response.json()
    
    def get_departures(self, airport, begin, end):
        """ Method to fetch departures from a specific airport within a time range. """
        response = requests.get(
            f"https://opensky-network.org/api/flights/departure",
            params={"airport": airport, "begin": begin, "end": end},
            headers=self.token_manager.headers(),
        )
        response.raise_for_status()
        return response.json()
    
    def get_state_bbox(self, lamin, lamax, lomin, lomax):
        """ Method to fetch states within a bounding box. """
        response = requests.get(
            "https://opensky-network.org/api/states/all",
            params={"lamin": lamin, "lamax": lamax, "lomin": lomin, "lomax": lomax},
            headers=self.token_manager.headers(),
        )
        response.raise_for_status()
        return response.json()


if __name__ == "__main__":
    # The OpenSky flights API expects `begin` and `end` as UNIX timestamps
    # (seconds since epoch) and `end` must be greater than `begin`.
    begin_dt = datetime(2026, 6, 1)
    end_dt = datetime(2026, 6, 1) + timedelta(hours=1)
    begin_ts = int(begin_dt.timestamp())
    end_ts = int(end_dt.timestamp())
    BBOX = {
        "lamin": 49.0,   # south
        "lamax": 61.0,   # north  
        "lomin": -11.0,  # west
        "lomax": 15.0    # east
    }
    # Create a single shared instance for your script.
    tokens = TokenManager()
    client = OpenSkyClient(tokens)

    try:
        response = client.get_state_bbox(**BBOX)
        print(response)
    except requests.exceptions.HTTPError as e:
        print("HTTP error fetching states:", e)
    except Exception as e:
        print("Error fetching states:", e)

