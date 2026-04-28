# MARL·FLIX — Netflix-style UI for the Multi-Agent Movie Recommender

Built with Next.js 14 (App Router), TypeScript, Tailwind CSS, and Framer Motion.

## Develop

```bash
cd frontend
npm install
# in another terminal: start the python backend
#   uvicorn backend.app:app --port 8000 --reload
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

Open http://localhost:3000 — the onboarding flow asks the user to pick at least
3 movies they like, matches them to the closest of 5 RL-trained personas, and
then renders a Netflix-style home with rows from the chosen model
(SVD / DQN / MAPPO / QMIX / Ensemble).

Click any tile to open a "Why this?" modal that shows which agent in the
council ranked it where — the model's reasoning becomes a UX feature.
