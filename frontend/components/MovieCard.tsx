"use client";

import { motion } from "framer-motion";
import { Movie } from "@/lib/api";
import { Star } from "lucide-react";

interface Props {
  movie: Movie;
  onClick?: () => void;
  selected?: boolean;
  width?: string;
}

export default function MovieCard({ movie, onClick, selected, width = "w-44" }: Props) {
  return (
    <motion.div
      whileHover={{ scale: 1.08, y: -8, zIndex: 30 }}
      transition={{ type: "spring", stiffness: 250, damping: 18 }}
      className={`relative ${width} flex-shrink-0 cursor-pointer rounded-md overflow-hidden ring-1 ${
        selected ? "ring-netflix-red ring-2" : "ring-white/10"
      }`}
      onClick={onClick}
    >
      <div className="aspect-[2/3] bg-netflix-gray relative">
        {movie.poster_url ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={movie.poster_url} alt={movie.title} className="w-full h-full object-cover" />
        ) : (
          <div className="w-full h-full flex items-center justify-center text-xs text-white/40 px-2 text-center">
            {movie.title}
          </div>
        )}
        <div className="absolute inset-0 bg-gradient-to-t from-black/90 via-black/20 to-transparent opacity-0 hover:opacity-100 transition-opacity duration-200 flex flex-col justify-end p-3">
          <div className="text-white text-sm font-semibold leading-tight">{movie.title}</div>
          <div className="flex items-center gap-2 mt-1 text-[11px] text-white/80">
            <Star size={11} className="text-yellow-400 fill-yellow-400" />
            <span>{movie.avg_rating.toFixed(2)}</span>
            <span>· {movie.year || "—"}</span>
          </div>
          <div className="mt-1 flex flex-wrap gap-1">
            {movie.genres.slice(0, 3).map((g) => (
              <span key={g} className="text-[9px] px-1.5 py-0.5 rounded bg-white/15 text-white/85">{g}</span>
            ))}
          </div>
        </div>
        {selected && (
          <div className="absolute top-2 right-2 bg-netflix-red text-white text-xs font-bold rounded-full w-6 h-6 flex items-center justify-center">
            ✓
          </div>
        )}
      </div>
    </motion.div>
  );
}
