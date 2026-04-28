import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "MARL Movie Recommender",
  description: "Multi-agent reinforcement learning movie recommender — UB EAS546.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="bg-netflix-black">
      <body className="bg-netflix-black text-netflix-light min-h-screen antialiased">{children}</body>
    </html>
  );
}
