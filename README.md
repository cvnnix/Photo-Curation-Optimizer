# Photo Curation Optimizer

Finds the photos in your own library that fit an aesthetic you choose, for
example for a social media photo dump. It runs on your PC and you use it from
your phone. Your photos stay on your own network.

| Stage | What it does | Status |
| --- | --- | --- |
| 1. Pipeline | Loads photos into SQLite, flags blurry shots, screenshots and near-duplicates | Works |
| 2. Taste model | Reads a vibe from a screenshot or description, learns from side-by-side choices, ranks photos, and reports accuracy on held-out choices | Works |
| 3. Post builder | Picks the best varied set for 1 to 20 slides with integer programming, puts it in order, and suggests edits | Works |
| 4. Profile planner | Plans up to 24 posts that share no photos, picks their covers and arranges the grid | Works, new |
| 5. Full evaluation | Compares the picks with random picks and simple baselines | Planned |

## Use it (Windows)

1. Install 64-bit [Python](https://www.python.org/downloads/) 3.12 to 3.15.
2. Double-click **Start photo dump.bat**. The first time, it sets itself up,
   downloads the image model (about 360 MB) and asks for your folder of photos.
3. Scan the QR code with your phone on the same Wi-Fi. In Safari, tap Share >
   Add to Home Screen to get an icon. If Windows asks about network access,
   allow **private networks** only.

To get a new version, tap **Update app** on the phone's Photos page. Your PC
downloads it from this repository, tries it out and restarts. If it doesn't start
properly, the old version and your data come back.

Use **Add photos.bat** to load another folder, or send photos from the phone with
**Add photos** and **Take a photo**. **Get my new iPhone photos** fetches the last 7
days in one tap. It runs a small iPhone Shortcut that you build once, following the
steps on the page (a web page can't open the photo library itself). Photos you already
have are skipped, also if they came by cable. All of these are saved in `added photos`
in the data folder and get the same checks. Nothing in your photo folders is
ever changed or deleted.

On the phone: **Vibe** sets the look, **Choose** teaches it your taste,
**Best** shows the ranking, and **Post** builds a finished set in slide order. Tap
a slide to lock, swap or remove it, or press and hold to drag it into place. Tap a
photo to see how closely it matches the vibe and which edits would help. Slides that
don't match are marked, with the reason. **Edit** changes brightness, contrast,
saturation and warmth, with the suggested edits marked on the sliders, and **Save to
phone** gives you the edited photo at full size.
**Post > Profile** plans several posts at once and shows their covers as a grid
you can rearrange.

Your data lives in `photo-dump-data` in your user folder, apart from the app, so
you can replace the app without losing anything. Anyone on your Wi-Fi who has
the link can see the photos, and the connection is not encrypted, so use it at
home and not on public Wi-Fi. To get a new link, delete `key.txt` in that folder and
restart. If your PC's address changes, scan the new code and add the icon again.

On Mac or Linux: `pip install -r requirements.txt`, then `python -m photodump.launch start`.

## How it works

**Looks, not subjects.** Eight numbers describe how a photo looks: brightness,
contrast, saturation, warmth, vividness, dark share, light share and clutter. A
screenshot of a feed is cut into its photos, and each photo in the library is
scored by its distance to those examples. Qualities the examples agree on count
most. Descriptions are matched against a list of about 70 words, and the page
shows which ones it understood.

**Learning from choices.** Each photo has a hidden score that is linear in the
match to the vibe, the eight numbers, and 20 principal components of
[SigLIP 2](https://arxiv.org/abs/2502.14786) image embeddings. "Neither fits" is
a third option with its own score, so the model learns a cutoff as well as an
order. This is a conditional logit with an outside option. The prior trusts only the vibe. Newton's method finds the best weights, a Laplace
approximation gives their uncertainty, and the marginal likelihood sets how much
to trust each group of features. The next question is the pair expected to teach
the most.

**Building a post.** Photos are grouped into kinds that look alike. An integer
program then maximizes the total chance of fitting, minus a cost that grows with
each repeat of a kind, with limits on near-identical photos and on photos taken
within the same ten minutes. HiGHS solves it to proven optimality. Photos below
the cutoff are left out, so a post can come back short; you can choose to fill
it. The slide order is the exact shortest path (Held-Karp) that starts at the
best photo, avoids similar neighbors and keeps color and light flowing.

**Planning a profile.** Covers are chosen first, as a varied set of the best
photos. A second integer program shares out the other photos: no photo is used
twice, each post stays close to the light and color of its cover, repeats of a
kind are spread over the posts, and posts are equally long when photos run out.
The covers are then arranged on a three-column grid by local search from 20
random starts, so that neighbors differ in subject but not sharply in color.
Choosing covers before the rest is a shortcut: each step is solved well, but the
whole plan is not proven best.

**Vibe match.** The percentage is the average closeness of the eight look numbers
to the example images: `exp(-z^2 / 2)`, where z is the distance from the average
example in units of how much the examples vary. The examples' own match with each
other is shown for comparison. Edits are suggested by trying them on the photo
and measuring again. Percentages are rounded to 5, and slider names are the ones
in iPhone Photos, whose exact effect differs a little from the simulation.

A photo "doesn't match" when nine in ten examples match the other examples better,
or when your choices say it doesn't fit. The reason names up to three of the eight
numbers, those furthest from the examples.

**Editing.** An edit is four numbers in the database. The original file is never
changed: edited previews and the full-size JPEG are made from it when needed. The
phone's graphics chip draws the live preview with the same arithmetic. An edited photo is matched,
ranked and used in posts as it looks after the edit.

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
| `photodump/post.py` | Choosing the set (integer program) and ordering it |
| `photodump/profile.py` | Planning several posts and arranging their covers |
| `photodump/match.py` | Vibe match and edit suggestions |
| `photodump/web.py`, `static/index.html` | The phone page |
| `photodump/edits.py` | Your edits, and the edited photo at full size |
| `photodump/uploads.py` | Photos sent from the phone |
| `photodump/update.py`, `launch.py` | Downloading a new version, and switching to it safely |

The database is `photos.db`, which any SQLite tool can open. For example:

```sql
-- How has my style changed by month?
SELECT substr(taken_at, 1, 7) AS month, COUNT(*) AS photos,
       ROUND(AVG(warmth), 3) AS warmth, ROUND(AVG(clutter), 3) AS clutter
FROM clean_photos JOIN features f ON f.photo_id = id JOIN style s ON s.photo_id = id
WHERE taken_at IS NOT NULL
GROUP BY month ORDER BY month;
```

Run the tests with `python -m pytest`. They also run on Windows and Linux after
every push.

The image model's weights are released by Google under Apache 2.0 and are
downloaded from Google's servers, not included here.

The page uses the [Jost](https://indestructibletype.com/Jost.html) typeface, under the
SIL Open Font License (`photodump/static/jost-license.txt`).
