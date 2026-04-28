"use client";

import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { api, Movie, OnboardingMatch, RecommendResponse } from "@/lib/api";
import Onboarding from "@/components/Onboarding";
import Hero from "@/components/Hero";
import Row from "@/components/Row";
import WhyThisModal from "@/components/WhyThisModal";
import ModelSwitcher from "@/components/ModelSwitcher";

const PERSONA_LABELS: Record<string, string> = {
  explorer: "Genre Explorer",
  loyalist: "Actor Loyalist",
  follower: "Rating Follower",
  niche_hunter: "Hidden-Gem Hunter",
  mood_switcher: "Mood Switcher",
};

export default function Page() {
  const [phase, setPhase] = useState<"onboard" | "home">("onboard");
  const [watched, setWatched] = useState<number[]>([]);
  const [match, setMatch] = useState<OnboardingMatch | null>(null);
  const [recs, setRecs] = useState<RecommendResponse | null>(null);
  const [model, setModel] = useState("ensemble");
  const [available, setAvailable] = useState({ dqn: false, mappo: false, qmix: false });
  const [whyTarget, setWhyTarget] = useState<Movie | null>(null);

  useEffect(() => {
    api.health().then((h) => setAvailable(h.models as any));
  }, []);

  const fetchRecs = async (newModel = model) => {
    const persona = match?.primary || null;
    const r = await api.recommend(watched, newModel, persona, 30);
    setRecs(r);
  };

  useEffect(() => {
    if (phase === "home") fetchRecs(model);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, model]);

  if (phase === "onboard") {
    return (
      <Onboarding
        onDone={(liked, m) => {
          setWatched(liked);
          setMatch(m);
          setPhase("home");
        }}
      />
    );
  }

  const hero = recs?.rows?.[0]?.movies?.[0] || null;

  return (
    <main className="bg-netflix-black min-h-screen pb-20">
      <header className="fixed top-0 left-0 right-0 z-40 bg-gradient-to-b from-black/95 to-black/0 backdrop-blur-sm">
        <div className="flex items-center justify-between px-8 py-4">
          <div className="flex items-center gap-8">
            <div className="text-netflix-red font-extrabold text-2xl tracking-tight">MARL·FLIX</div>
            <nav className="hidden md:flex gap-6 text-sm text-white/80">
              <a className="hover:text-white">Home</a>
              <a className="hover:text-white">Agents</a>
              <a className="hover:text-white">Catalog</a>
              <a className="hover:text-white">Compare</a>
            </nav>
          </div>
          <div className="text-xs text-white/60">
            Matched persona:{" "}
            <span className="text-white font-semibold">
              {match?.primary ? PERSONA_LABELS[match.primary] : "—"}
            </span>
          </div>
        </div>
      </header>

      <Hero movie={hero} onMore={() => hero && setWhyTarget(hero)} />

      <div className="px-8 mt-2">
        <ModelSwitcher value={model} onChange={setModel} available={available} />
      </div>

      {recs?.rows?.map((row) => (
        <Row
          key={row.row}
          title={row.row}
          subtitle={
            row.row.toLowerCase().includes("top picks")
              ? `model · ${recs.model}` + (recs.persona ? ` · ${recs.persona}` : "")
              : undefined
          }
          movies={row.movies}
          onClick={(m) => setWhyTarget(m)}
        />
      ))}

      {recs?.contributions && Object.keys(recs.contributions).length > 0 && (
        <>
          <div className="px-8 mt-12 mb-2">
            <h2 className="text-2xl font-semibold text-white">Inside the agent council</h2>
            <p className="text-sm text-white/60">Each agent's individual top picks for you — visible only on the ensemble view.</p>
          </div>
          {Object.entries(recs.contributions).map(([agent, movies]) => (
            <Row key={agent} title={`Agent · ${agent}`} subtitle="that agent's top picks" movies={movies} onClick={(m) => setWhyTarget(m)} />
          ))}
        </>
      )}

      <WhyThisModal movie={whyTarget} watched={watched} onClose={() => setWhyTarget(null)} />
    </main>
  );
}
