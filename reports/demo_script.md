# Demo script — 3-minute walkthrough

For the live presentation. The whole demo runs locally and needs only:

  * one terminal with `uvicorn backend.app:app --port 8000` running
  * one terminal with `cd frontend && npm run dev`
  * a browser at http://localhost:3000

## Beats

**0:00 — Intro (15s)**
> "We treat movie recommendation as a *multi-agent exploration problem*. Five
> RL agents — each with its own taste — browse MovieLens-25M and learn what
> to watch. Then we fuse their policies into recommendations for real users."

**0:15 — Onboarding (30s)**
- Pick 3-5 favorite movies on the onboarding screen.
- Click "Build my recommendations".
- Point out the matched-persona pill in the header (e.g. "Genre Explorer").

**0:45 — Hero + first row (30s)**
- Hover the hero — Netflix-style scale animation, "Why this?" CTA.
- Scroll one row to the right, hover any card. Talk briefly about the cast,
  rating, year.

**1:15 — "Why this?" modal (45s)**
- Click any card → modal opens.
- Read out the per-agent ranks: e.g. "Genre Explorer ranked it #2,
  Actor Loyalist had it at #4, but Niche-Hunter said #87 — so the council
  agreed it's a hit."
- This is the big differentiator: most consumer recommenders never expose
  the policy.

**2:00 — Compare policies (40s)**
- Click the model switcher, toggle between Ensemble → SVD → DQN → MAPPO →
  QMIX.
- The same user, four different recommenders. Note the subtle changes:
  SVD goes for *popular high-rated*, MAPPO/QMIX include more *coverage*
  picks.

**2:40 — Inside the council (15s)**
- Scroll past the main rows, show the per-agent rows ("Agent · explorer",
  "Agent · niche_hunter", …).
- Each agent's individual top picks — proves the personas specialize, not
  collapse onto each other.

**2:55 — Wrap (5s)**
> "End-to-end multi-agent RL pipeline on 25 M ratings, with a UI that
> exposes the policy. Code on GitHub. Thanks!"

## Talking points if asked

  * "Why MAPPO and QMIX, not just one?" — MAPPO learns coordination through a
    centralized critic; QMIX learns it through value factorization. They are
    complementary; the ensemble combines both.
  * "Why coverage reward?" — without it, all agents converge on the popular
    top-100 and there's no point coordinating. The cooperation reward is
    what makes "council" meaningful.
  * "Cold start" — the first row in the UI is computed without any
    history-trained user vector, so the system always works for brand-new
    users.
