"""Exercise profile-collection retry and persistence behavior."""

from coordinated_influence_detector.collector import collect_user_profiles, save_user_profiles
from coordinated_influence_detector.db import get_conn

conn = get_conn()
c = conn.cursor()

c.execute("SELECT username FROM accounts WHERE created_utc IS NULL AND username IS NOT NULL")
usernames = [row[0] for row in c.fetchall()]
conn.close()

print(f"Found {len(usernames)} accounts missing profile data with a known username.")

if usernames:
    items, dataset_id = collect_user_profiles(usernames[:15])
    if items:
        stats = save_user_profiles(items)
        print(stats)
else:
    print("No retryable usernames -- STORE_RAW_USERNAME was probably false when these were collected.")
