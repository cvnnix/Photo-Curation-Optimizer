# Photo Curation Optimizer

Finds the photos in your own library that fit an aesthetic you choose, for
example for a social media photo dump. It runs on your PC and you use it from
your phone. Your photos stay on your own network.

| Stage | What it does | Status |
| --- | --- | --- |
| 1. Pipeline | Loads photos into SQLite, flags blurry shots, screenshots and near-duplicates | Works |
| 2. Taste model | Reads a vibe from a screenshot or description, learns from side-by-side choices, ranks photos, and reports accuracy on held-out choices | Works, new |
| 3. Set selection | Picks 10 to 20 photos that fit and are varied, using integer programming | Planned |
| 4. Full evaluation | Compares the picks with random picks and simple baselines | Planned |

## Use it (Windows)

1. Install 64-bit [Python](https://www.python.org/downloads/) 3.12 to 3.15.
2. Double-click **Start photo dump.bat**. The first time, it sets itself up,
   downloads the image model (about 360 MB) and asks for your folder of photos.
3. Scan the QR code with your phone on the same Wi-Fi. In Safari, tap Share >
   Add to Home Screen to get an icon. If Windows asks about network access,
   allow **private networks** only.

Use **Add photos.bat** to load another folder. Nothing in your photo folders is
ever changed or deleted.

On the phone: **Vibe** sets the look, **Choose** teaches it your taste, and
**Best** shows the ranking.

Your data lives in `photo-dump-data` in your user folder, apart from the app, so
you can replace the app without losing anything. Anyone on your Wi-Fi who has
the link can see the photos, and the connection is not encrypted, so use it at
home and not on public Wi-Fi. To get a new link, delete `key.txt` in that folder and
restart. If your PC's address changes, scan the new code and add the icon again.

On Mac or Linux: `pip install -r requirements.txt`, then `python -m photodump start`.

## How it works

**Looks, not subjects.** Eight numbers describe how a photo looks: brightness,
contrast, saturation, warmth, vividness, dark share, light share and clutter. A
screenshot of a feed is cut into its photos, and each photo in the library is
scored by its distance to those examples. Qualities the examples agree on count
most. Descriptions are matched against a list of about 70 words, and the page
shows which ones it understood.

**Learning from choices.** Each photo has a hidden score that is linear in the
match to the vibe, the eight numbers, and 20 principal components of
[SigLIP 2](https://arxiv.org/abs/2502.14786) image embeddings. The chance that
you pick A over B is `sigmoid(score A - score B)`, a Bradley-Terry model. The
prior trusts only the vibe. Newton's method finds the best weights, a Laplace
approximation gives their uncertainty, and the marginal likelihood sets how much
to trust each group of features. The next question is the pair expected to teach
the most.

**Honest testing.** One question in five is a random pair whose answer is never
used for learning. Accuracy is reported on those only, with a 95% Wilson interval
and next to the accuracy of the vibe alone.

**Limits.** Results describe one person's taste. Photos in test questions can
also appear in learning questions, so accuracy is for this library, not for
unseen ones. The blur and similarity cutoffs in `flags.py` are starting guesses.

| File | Job |
| --- | --- |
| `photodump/db.py` | Tables and the `clean_photos` view |
| `photodump/scan.py`, `features.py`, `flags.py` | Incremental loading, measurements, clean-up rules, data checks |
| `photodump/style.py` | Style numbers, splitting grids, reading descriptions |
| `photodump/model.py` | SigLIP 2 image model in plain NumPy |
| `photodump/taste.py` | The Bayesian taste model, question picking and evaluation |
| `photodump/web.py`, `static/index.html` | The phone page |

The database is `photos.db`, which any SQLite tool can open. For example:

```sql
-- How has my style changed by month?
SELECT substr(taken_at, 1, 7) AS month, COUNT(*) AS photos,
       ROUND(AVG(warmth), 3) AS warmth, ROUND(AVG(clutter), 3) AS clutter
FROM clean_photos JOIN features f ON f.photo_id = id JOIN style s ON s.photo_id = id
WHERE taken_at IS NOT NULL
GROUP BY month ORDER BY month;
```

Run the tests with `python -m pytest`.

The image model's weights are released by Google under Apache 2.0 and are
downloaded from Google's servers, not included here.
