"use client";

import { motion } from "framer-motion";
import { Movie } from "@/lib/api";
import { Play, Info, Star } from "lucide-react";

interface Props {
  movie: Movie | null;
  onMore?: () => void;
}

export default function Hero({ movie, onMore }: Props) {
  if (!movie) return null;
  return (
    <motion.section
      key={movie.idx}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.6 }}
      className="relative h-[70vh] min-h-[420px] w-full overflow-hidden"
    >
      {movie.backdrop_url ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={movie.backdrop_url}
          alt={movie.title}
          className="absolute inset-0 w-full h-full object-cover scale-105"
        />
      ) : (
        <div className="absolute inset-0 bg-gradient-to-br from-purple-900 via-netflix-dark to-black" />
      )}
      <div className="absolute inset-0 bg-hero-gradient" />
      <div className="relative z-10 max-w-3xl px-8 pt-32">
        <div className="text-xs uppercase tracking-widest text-netflix-red font-bold mb-3">
          MARL Top Pick · {movie.year || ""}
        </div>
        <h1 className="text-5xl md:text-6xl font-extrabold text-white drop-shadow-2xl mb-4">
          {movie.title.replace(/\s*\(\d{4}\)\s*$/, "")}
        </h1>
        <div className="flex items-center gap-3 mb-4 text-white/90 text-sm">
          <Star className="text-yellow-400 fill-yellow-400" size={16} />
          <span>{movie.avg_rating.toFixed(2)} / 5</span>
          <span className="opacity-50">·</span>
          <span>{movie.n_ratings.toLocaleString()} ratings</span>
          <span className="opacity-50">·</span>
          <span>{movie.genres.slice(0, 3).join(" · ")}</span>
        </div>
        <p className="text-white/80 max-w-2xl line-clamp-3 mb-6">
          {movie.overview || "An algorithmically chosen pick from your multi-agent recommendation team."}
        </p>
        <div className="flex gap-3">
          <button className="bg-white text-black font-semibold px-6 py-2.5 rounded flex items-center gap-2 hover:bg-white/90">
            <Play className="fill-black" size={18} /> Play
          </button>
          <button
            onClick={onMore}
            className="bg-white/15 backdrop-blur text-white font-semibold px-6 py-2.5 rounded flex items-center gap-2 hover:bg-white/30"
          >
            <Info size={18} /> Why this?
          </button>
        </div>
      </div>
    </motion.section>
  );
}
