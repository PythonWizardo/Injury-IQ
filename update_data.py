"""Step 0 – downloads the newest public data into daten/ (run before build_player_weeks.py to refresh).

  * Transfermarkt match data (David Cariboo's dataset, public bucket used by github.com/dcaribou/transfermarkt-datasets)
  * Transfermarkt injury histories (github.com/salimt/football-datasets)

The pipeline then extends automatically to the newest week in the data: in the running season the dashboard shows the
latest Monday, and weeks whose 14-day outcome is not known yet are marked as such.

Usage:  python3 update_data.py
"""
import os
import urllib.request

BUCKET = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
TABLES = ["appearances", "games", "club_games", "players", "player_valuations", "clubs", "game_events", "transfers"]
INJURIES = ("https://raw.githubusercontent.com/salimt/football-datasets/main/datalake/transfermarkt/player_injuries/"
            "player_injuries_updated_20260929.csv")

os.makedirs("daten/transfermarkt_dcaribou", exist_ok=True)
os.makedirs("daten/verletzungen", exist_ok=True)
for t in TABLES:
    dst = f"daten/transfermarkt_dcaribou/{t}.csv.gz"
    print("downloading", t)
    urllib.request.urlretrieve(BUCKET + t + ".csv.gz", dst)
print("downloading injuries")
urllib.request.urlretrieve(INJURIES, "daten/verletzungen/player_injuries.csv")
print("done – now run: python3 build_player_weeks.py")
