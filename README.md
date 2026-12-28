# Photo Curation Optimizer

Looks through a folder of photos and helps you pick a set for a social media
post. It runs on your PC and you use it from your phone. Your photos stay on
your own network.

**Stage 1 (this version):** loads photos into a SQL database, hides blurry
shots, screenshots and near-duplicates, and shows the result on a phone page
where you can overrule it. Nothing in your photo folder is changed or deleted.

Next: learn your aesthetic from quick either/or choices, then pick the best set
with an optimizer and test it against your own picks.

## Set up (Windows)

1. Install [Python](https://www.python.org/downloads/) 3.12 to 3.15 (64-bit).
2. Open PowerShell in this folder and run:

   ```powershell
   py -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

3. In File Explorer, open **iCloud Photos**, select one month or one trip,
   right-click and choose **Always keep on this device**. Wait for the
   downloads to finish.

## Use it

```powershell
.venv\Scripts\python -m photodump scan "C:\path\to\your\iCloud Photos"
.venv\Scripts\python -m photodump serve
```

To copy the folder's path, click the address bar in File Explorer. Photos that
are still only in iCloud are skipped, not downloaded.

`serve` shows a QR code. With your phone on the same Wi-Fi, scan it, then in
Safari tap Share > Add to Home Screen. If Windows asks about network access,
allow **private networks** only.

Anyone with the link who is on your Wi-Fi can see the scanned photos, and the
connection is not encrypted, so use it at home and not on public Wi-Fi. To get
a new link, delete `data/key.txt` and restart. If your PC's address changes, the
Home Screen icon stops working: scan the new code and add it again.

## How it works

| File | Job |
| --- | --- |
| `photodump/db.py` | Database tables and the `clean_photos` view |
| `photodump/features.py` | Reads date, camera and location, and measures the pixels |
| `photodump/scan.py` | Loads only new or changed files, logs errors, checks the data |
| `photodump/flags.py` | The clean-up rules and their thresholds |
| `photodump/web.py`, `static/index.html` | The phone page |

The blur and similarity thresholds at the top of `flags.py` are starting guesses. Blur can
also be part of an aesthetic, so treat flags as suggestions. After changing
a threshold, scan again: photos are not re-read, only re-flagged.

Your data is in `data/photos.db`, which any SQLite tool can open. For example:

```sql
-- How has my style changed by month?
SELECT substr(taken_at, 1, 7) AS month, COUNT(*) AS photos,
       ROUND(AVG(warmth), 3) AS warmth, ROUND(AVG(brightness), 3) AS brightness
FROM clean_photos JOIN features ON photo_id = id
WHERE taken_at IS NOT NULL
GROUP BY month ORDER BY month;
```

Run the tests with `.venv\Scripts\python -m pytest`.
