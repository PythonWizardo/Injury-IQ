"""Step 0 – downloads the newest public data into daten/ (run before build_player_weeks.py to refresh).

  * Transfermarkt match data (David Cariboo's dataset, public bucket used by github.com/dcaribou/transfermarkt-datasets)
  * Transfermarkt injury histories (github.com/salimt/football-datasets)

The pipeline then extends automatically to the newest week in the data: in the running season the dashboard shows the
latest Monday, and weeks whose 14-day outcome is not known yet are marked as such.

Usage:  python3 update_data.py
"""
import os
import sys
import urllib.request

BUCKET = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
TABLES = ["appearances", "games", "club_games", "players", "player_valuations", "clubs", "game_events", "transfers"]
INJURIES = ("https://raw.githubusercontent.com/salimt/football-datasets/main/datalake/transfermarkt/player_injuries/"
            "player_injuries_updated_20260929.csv")

UA = {"User-Agent": "Mozilla/5.0 (InjuryIQ university course project)"}  # the bucket refuses Python's default agent
FLAG = "daten/.incomplete"


def fetch(url, dst):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(dst + ".part", "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(dst + ".part", dst)


os.makedirs("daten/transfermarkt_dcaribou", exist_ok=True)
os.makedirs("daten/verletzungen", exist_ok=True)
try:
    for t in TABLES:
        print("downloading", t)
        fetch(BUCKET + t + ".csv.gz", f"daten/transfermarkt_dcaribou/{t}.csv.gz")
    print("downloading injuries")
    fetch(INJURIES, "daten/verletzungen/player_injuries.csv")
except Exception as e:  # source down or blocked: keep the current model and scores, the rest of the update still runs
    open(FLAG, "w").write(str(e))
    print("download failed, current scores are kept:", type(e).__name__, e)
    sys.exit(0)
if os.path.exists(FLAG):
    os.remove(FLAG)
print("done – now run: python3 build_player_weeks.py")
