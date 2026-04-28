"use client";

import { useRef } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { Movie } from "@/lib/api";
import MovieCard from "./MovieCard";

interface Props {
  title: string;
  subtitle?: string;
  movies: Movie[];
  onClick?: (m: Movie) => void;
  selected?: Set<number>;
}

export default function Row({ title, subtitle, movies, onClick, selected }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const scroll = (dir: 1 | -1) => {
    if (!ref.current) return;
    ref.current.scrollBy({ left: dir * (ref.current.clientWidth - 80), behavior: "smooth" });
  };
  if (!movies.length) return null;
  return (
    <section className="relative group/row pl-8 my-8">
      <div className="flex items-baseline gap-3 mb-3">
        <h2 className="text-xl font-semibold text-white">{title}</h2>
        {subtitle && <span className="text-xs text-white/50">{subtitle}</span>}
      </div>
      <button
        onClick={() => scroll(-1)}
        className="hidden group-hover/row:flex absolute left-0 top-1/2 -translate-y-1/2 z-20 bg-black/70 hover:bg-black/90 w-8 h-24 items-center justify-center rounded-r"
      >
        <ChevronLeft className="text-white" />
      </button>
      <button
        onClick={() => scroll(1)}
        className="hidden group-hover/row:flex absolute right-0 top-1/2 -translate-y-1/2 z-20 bg-black/70 hover:bg-black/90 w-8 h-24 items-center justify-center rounded-l"
      >
        <ChevronRight className="text-white" />
      </button>
      <div ref={ref} className="flex gap-3 overflow-x-auto no-scrollbar pr-8 pb-2">
        {movies.map((m) => (
          <MovieCard
            key={m.idx}
            movie={m}
            onClick={() => onClick?.(m)}
            selected={selected?.has(m.idx)}
          />
        ))}
      </div>
    </section>
  );
}
