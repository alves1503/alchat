import { cn } from "@/lib/utils";

/** Versão 2D do Bit: identifica as respostas do assistente. Pisca devagar enquanto gera. */
export function BitAvatar({ className, busy }: { className?: string; busy?: boolean }) {
  return (
    <svg viewBox="0 0 32 32" className={cn("bit-avatar shrink-0", className)} data-busy={busy || undefined} aria-hidden="true">
      <line x1="16" y1="4.5" x2="16" y2="8" stroke="var(--muted)" strokeWidth="1.5" strokeLinecap="round" />
      <circle className="bit-avatar-bulb" cx="16" cy="3.6" r="2" fill="var(--accent)" />
      <rect x="3" y="14" width="2.6" height="6" rx="1.3" fill="var(--accent)" />
      <rect x="26.4" y="14" width="2.6" height="6" rx="1.3" fill="var(--accent)" />
      <rect x="5" y="8" width="22" height="18" rx="6.5" fill="var(--surface)" stroke="var(--line-strong)" strokeWidth="1.25" />
      <rect x="8" y="11.2" width="16" height="11" rx="4" fill="#14161a" />
      <g className="bit-avatar-eyes" fill="#5cd0da">
        <rect x="11.6" y="13.6" width="2.6" height="4.4" rx="1.3" />
        <rect x="17.8" y="13.6" width="2.6" height="4.4" rx="1.3" />
      </g>
      <path d="M14.2 19.6q1.8 1.4 3.6 0" stroke="#5cd0da" strokeWidth="1.1" fill="none" strokeLinecap="round" />
    </svg>
  );
}
