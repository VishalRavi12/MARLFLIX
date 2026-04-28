"use client";

import { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { X, Bot } from "lucide-react";
import { api, Movie, ExplainResponse } from "@/lib/api";

const PERSONA_COLORS: Record<string, string> = {
  explorer: "#2196F3",
  loyalist: "#FF9800",
  follower: "#E91E63",
  niche_hunter: "#9C27B0",
  mood_switcher: "#4CAF50",
  dqn: "#999",
};

interface Props {
  movie: Movie | null;
  watched: number[];
  onClose: () => void;
}

export default function WhyThisModal({ movie, watched, onClose }: Props) {
  const [data, setData] = useState<ExplainResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!movie) {
      setData(null);
      return;
    }
    setLoading(true);
    api.explain(watched, movie.idx).then((d) => {
      setData(d);
      setLoading(false);
    });
  }, [movie, watched]);

  return (
    <AnimatePresence>
      {movie && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={onClose}
        >
          <motion.div
            initial={{ scale: 0.92 }}
            animate={{ scale: 1 }}
            exit={{ scale: 0.92 }}
            transition={{ type: "spring", damping: 22, stiffness: 220 }}
            className="bg-netflix-dark border border-white/10 rounded-2xl w-full max-w-3xl overflow-hidden relative"
            onClick={(e) => e.stopPropagation()}
          >
            <button onClick={onClose} className="absolute top-4 right-4 z-10 text-white/70 hover:text-white">
              <X />
            </button>
            <div className="relative h-72 bg-netflix-gray overflow-hidden">
              {movie.backdrop_url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={movie.backdrop_url} alt={movie.title} className="w-full h-full object-cover" />
              ) : null}
              <div className="absolute inset-0 bg-gradient-to-t from-netflix-dark via-netflix-dark/40 to-transparent" />
              <div className="absolute bottom-4 left-6 right-6">
                <h2 className="text-3xl font-bold text-white">{movie.title}</h2>
                <div className="text-sm text-white/70 mt-1">
                  {movie.year || "—"} · ⭐ {movie.avg_rating.toFixed(2)} · {movie.genres.slice(0, 3).join(" · ")}
                </div>
              </div>
            </div>
            <div className="p-6 space-y-5">
              <p className="text-white/85 leading-relaxed">{movie.overview}</p>
              {movie.cast?.length ? (
                <div className="text-sm text-white/70">
                  <span className="text-white/50">Cast: </span>
                  {movie.cast.slice(0, 5).join(", ")}
                </div>
              ) : null}
              <div>
                <div className="flex items-center gap-2 mb-3">
                  <Bot className="text-netflix-red" size={18} />
                  <h3 className="font-semibold text-white">Why our agents recommended this</h3>
                </div>
                {loading ? (
                  <div className="text-white/50 text-sm">analyzing per-agent contributions…</div>
                ) : (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    {data?.agents
                      ?.sort((a, b) => (a.rank ?? 1e9) - (b.rank ?? 1e9))
                      .map((a) => {
                        const base = a.persona.replace("qmix-", "");
                        const color = PERSONA_COLORS[base] || "#888";
                        return (
                          <div
                            key={a.persona}
                            className="flex items-center justify-between bg-white/5 border border-white/10 rounded px-3 py-2"
                          >
                            <div className="flex items-center gap-2">
                              <span
                                className="w-2 h-2 rounded-full"
                                style={{ background: color }}
                              />
                              <span className="text-sm text-white/90 capitalize">{a.persona.replace("_", " ")}</span>
                            </div>
                            <span className={`text-xs font-mono ${a.rank && a.rank <= 10 ? "text-green-400" : "text-white/40"}`}>
                              {a.rank ? `rank #${a.rank}` : "not in top 100"}
                            </span>
                          </div>
                        );
                      })}
                  </div>
                )}
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
