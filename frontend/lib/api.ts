export interface Movie {
  idx: number;
  movieId: number;
  title: string;
  year: number;
  genres: string[];
  avg_rating: number;
  n_ratings: number;
  poster_url?: string;
  backdrop_url?: string;
  overview?: string;
  cast?: string[];
  directors?: string[];
  tmdb_rating?: number;
}

export interface Persona {
  name: string;
  color: string;
  description: string;
}

export interface Row {
  row: string;
  movies: Movie[];
}

export interface RecommendResponse {
  model: string;
  persona: string | null;
  rows: Row[];
  contributions?: Record<string, Movie[]>;
}

export interface ExplainResponse {
  target: Movie;
  agents: { persona: string; rank: number | null }[];
}

export interface OnboardingMatch {
  matches: { persona: string; similarity: number }[];
  primary: string;
}

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, { ...init, headers: { "content-type": "application/json", ...(init?.headers || {}) } });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

export const api = {
  health: () => request<{ status: string; n_movies: number; models: Record<string, boolean> }>("/api/health"),
  popular: (limit = 24) => request<Movie[]>(`/api/movies/popular?limit=${limit}`),
  search: (q: string, limit = 20) => request<Movie[]>(`/api/movies/search?q=${encodeURIComponent(q)}&limit=${limit}`),
  movie: (idx: number) => request<Movie>(`/api/movies/${idx}`),
  personas: () => request<Persona[]>("/api/personas"),
  onboarding: (liked_idx: number[]) => request<OnboardingMatch>("/api/onboarding", { method: "POST", body: JSON.stringify({ liked_idx }) }),
  recommend: (watched_idx: number[], model = "ensemble", persona: string | null = null, k = 24) =>
    request<RecommendResponse>("/api/recommend", { method: "POST", body: JSON.stringify({ watched_idx, model, persona, k }) }),
  explain: (watched_idx: number[], target_idx: number) =>
    request<ExplainResponse>("/api/explain", { method: "POST", body: JSON.stringify({ watched_idx, target_idx }) }),
};
