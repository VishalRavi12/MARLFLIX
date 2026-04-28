"use client";

interface Props {
  value: string;
  onChange: (v: string) => void;
  available: { dqn: boolean; mappo: boolean; qmix: boolean };
}

export default function ModelSwitcher({ value, onChange, available }: Props) {
  const options: { id: string; label: string; on: boolean; tag?: string }[] = [
    { id: "ensemble", label: "Ensemble", on: true, tag: "all agents" },
    { id: "svd", label: "SVD", on: true, tag: "matrix-fact baseline" },
    { id: "dqn", label: "DQN", on: available.dqn, tag: "single-agent RL" },
    { id: "mappo", label: "MAPPO", on: available.mappo, tag: "central-critic MARL" },
    { id: "qmix", label: "QMIX", on: available.qmix, tag: "value-fact MARL" },
  ];
  return (
    <div className="flex gap-2 flex-wrap">
      {options.map((o) => (
        <button
          key={o.id}
          disabled={!o.on}
          onClick={() => onChange(o.id)}
          className={`px-3 py-1.5 rounded-full text-xs font-medium transition border ${
            value === o.id
              ? "bg-netflix-red text-white border-netflix-red"
              : o.on
              ? "bg-white/5 text-white/80 border-white/20 hover:bg-white/15"
              : "bg-transparent text-white/30 border-white/10 cursor-not-allowed"
          }`}
        >
          {o.label}
          <span className="ml-2 text-[9px] uppercase opacity-60">{o.tag}</span>
        </button>
      ))}
    </div>
  );
}
