"use client";

import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { api, Movie, OnboardingMatch } from "@/lib/api";
import MovieCard from "./MovieCard";

interface Props {
  onDone: (liked: number[], match: OnboardingMatch) => void;
}

export default function Onboarding({ onDone }: Props) {
  const [pool, setPool] = useState<Movie[]>([]);
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [loading, setLoading] = useState(true);
  const minPicks = 3;

  useEffect(() => {
    api.popular(40).then((m) => {
      setPool(m);
      setLoading(false);
    });
  }, []);

  const submit = async () => {
    const liked = Array.from(picked);
    const match = await api.onboarding(liked);
    onDone(liked, match);
  };

  return (
    <div className="min-h-screen bg-netflix-black text-netflix-light">
      <div className="max-w-6xl mx-auto px-6 pt-12 pb-32">
        <motion.div
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          className="text-center mb-10"
        >
          <div className="inline-block text-netflix-red font-bold tracking-widest text-xs mb-2">MARL · MOVIE-REC</div>
          <h1 className="text-4xl md:text-5xl font-extrabold text-white mb-2">Pick a few movies you love</h1>
          <p className="text-white/60">
            We&apos;ll match you to one of five reinforcement-learning agents trained on the MovieLens-25M catalog.
            <br />
            Choose at least <span className="text-white">{minPicks}</span>.
          </p>
        </motion.div>

        {loading ? (
          <div className="text-center text-white/50">loading the catalog…</div>
        ) : (
          <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-8 gap-3">
            {pool.map((m) => (
              <MovieCard
                key={m.idx}
                movie={m}
                width="w-full"
                selected={picked.has(m.idx)}
                onClick={() => {
                  const next = new Set(picked);
                  if (next.has(m.idx)) next.delete(m.idx);
                  else next.add(m.idx);
                  setPicked(next);
                }}
              />
            ))}
          </div>
        )}

        <motion.div
          initial={{ y: 40 }}
          animate={{ y: 0 }}
          className="fixed bottom-0 left-0 right-0 bg-gradient-to-t from-netflix-black via-netflix-black to-netflix-black/0 backdrop-blur p-4 flex items-center justify-between max-w-6xl mx-auto"
        >
          <div className="text-sm text-white/70 px-4">
            {picked.size} selected · {Math.max(0, minPicks - picked.size)} more to continue
          </div>
          <button
            onClick={submit}
            disabled={picked.size < minPicks}
            className="bg-netflix-red text-white font-semibold px-8 py-3 rounded disabled:opacity-30 hover:bg-red-700"
          >
            Build my recommendations →
          </button>
        </motion.div>
      </div>
    </div>
  );
}
