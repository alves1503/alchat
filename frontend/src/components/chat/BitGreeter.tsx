// Recepção do chat vazio: o Bit (robô 3D) acena, segue o cursor, comenta os elementos
// marcados com data-bit-say e reage ao composer. Carregado sob demanda (three.js é grande).
//
// Qualquer elemento da página pode "conversar" com o Bit:
//   data-bit-say="texto"  → ao passar o mouse (ou focar pelo teclado), ele olha, aponta e comenta.
//   data-bit-composer     → foco/digitação dentro dele fazem o Bit prestar atenção.
//   data-bit-load         → botão para onde ele aponta quando não há modelo carregado.

import { useCallback, useEffect, useRef, useState } from "react";
import { BitAvatar } from "@/components/chat/BitAvatar";
import { cn } from "@/lib/utils";
import type { ModelStatus } from "@/types/api";
import { BitScene, type Expression } from "./robot/BitScene";

const FACTS = [
  "Temperature 0 me faz escolher sempre o token mais provável.",
  "Mesma seed e mesmos parâmetros? Eu respondo igualzinho.",
  "Com RAG eu consulto seus documentos antes de responder. Meus pesos não mudam.",
  "Adaptadores LoRA ficam só na memória. Os pesos originais continuam intactos.",
  "Em CPU, cada token meu custa uns 0,15 a 0,4 segundo.",
  "Embaixo de cada resposta eu mostro tokens, velocidade e tempo até o primeiro token.",
  "No modo de raciocínio eu penso antes de responder. Fico mais lento, mas erro menos em lógica.",
  "Mais contexto significa mais RAM gasta com o KV cache.",
];
const TICKLES = ["Ei, isso faz cócegas!", "Uhuul!", "De novo! De novo!", "Cuidado, meus circuitos são sensíveis."];
const IDLE_SLEEP_MS = 30_000;
const FACT_EVERY_MS = 13_000;

interface Line {
  text: string;
  expression?: Expression;
  hold?: number;
  then?: () => void;
}

function greeting(): string {
  const h = new Date().getHours();
  const hi = h < 5 ? "Boa noite" : h < 12 ? "Bom dia" : h < 18 ? "Boa tarde" : "Boa noite";
  return `${hi}! Eu sou o Bit, o robô deste laboratório.`;
}

function rectCenter(el: Element) {
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
}

const pick = <T,>(xs: readonly T[]) => xs[Math.floor(Math.random() * xs.length)];
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

export default function BitGreeter({ status, className }: { status: ModelStatus | undefined; className?: string }) {
  const hostRef = useRef<HTMLDivElement>(null);
  const bubbleRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<BitScene | null>(null);
  const [webgl, setWebgl] = useState(true);
  const [line, setLine] = useState<{ id: number; text: string } | null>(null);
  const [typed, setTyped] = useState("");

  const reduced = useRef(typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches).current;
  const timers = useRef<number[]>([]);
  const lineId = useRef(0);
  const busyUntil = useRef(0);
  const lastActivity = useRef(Date.now());
  const sleeping = useRef(false);
  const engaged = useRef<Element | null>(null);
  const statusRef = useRef(status);
  statusRef.current = status;

  const clearTimers = () => {
    timers.current.forEach((id) => window.clearTimeout(id));
    timers.current = [];
  };
  const later = (fn: () => void, ms: number) => {
    timers.current.push(window.setTimeout(fn, ms));
  };

  /** Faz o Bit falar: efeito de digitação, boca animada e expressão; some sozinho depois. */
  const say = useCallback(
    ({ text, expression = "neutral", hold, then }: Line) => {
      const scene = sceneRef.current;
      clearTimers();
      const id = ++lineId.current;
      setLine({ id, text });
      scene?.setExpression(expression);
      const typeMs = reduced ? 0 : text.length * 22;
      const holdMs = hold ?? 1800 + text.length * 45;
      busyUntil.current = Date.now() + typeMs + holdMs;
      if (reduced) {
        setTyped(text);
      } else {
        setTyped("");
        scene?.setTalking(true);
        for (let i = 1; i <= text.length; i++) later(() => setTyped(text.slice(0, i)), i * 22);
      }
      later(() => scene?.setTalking(false), typeMs);
      later(() => {
        if (lineId.current !== id) return;
        setLine(null);
        if (!sleeping.current) scene?.setExpression("neutral");
        then?.();
      }, typeMs + holdMs);
    },
    [reduced],
  );

  /** Olha e aponta para um elemento por alguns instantes. */
  const pointAt = useCallback((selector: string, ms = 2600) => {
    const el = document.querySelector(selector);
    const scene = sceneRef.current;
    if (!el || !scene) return;
    engaged.current = el;
    scene.setFocus({ ...rectCenter(el), point: true, glide: true });
    window.setTimeout(() => {
      if (engaged.current === el) {
        engaged.current = null;
        sceneRef.current?.setFocus(null);
      }
    }, ms);
  }, []);

  const statusLine = useCallback((): Line => {
    const s = statusRef.current;
    if (s?.status === "loaded") return { text: `Hoje estou rodando o ${s.model_key}, direto na sua CPU. Pergunte o que quiser!`, expression: "happy", then: () => pointAt("[data-bit-starters]") };
    if (s?.status === "loading") return { text: "Estou carregando meu cérebro. Leva alguns segundos…", expression: "thinking" };
    if (s?.status === "error") return { text: "Algo deu errado ao carregar o modelo. O aviso aqui embaixo explica.", expression: "surprised", then: () => pointAt("[role=alert]") };
    return { text: "Estou sem cérebro agora. Carregue um modelo no botão aqui embaixo!", expression: "surprised", then: () => pointAt("[data-bit-load]", 3200) };
  }, [pointAt]);

  // --- Cena 3D: criação, ciclo de vida e descarte
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let scene: BitScene;
    try {
      scene = new BitScene(host, { reducedMotion: reduced });
    } catch {
      setWebgl(false);
      return;
    }
    sceneRef.current = scene;
    // Posiciona o balão a cada quadro, sem re-render do React. Ao lado da cabeça quando há
    // espaço (troca de lado quando o Bit desliza), acima da antena em palcos estreitos.
    let side: "left" | "right" | "top" = "right";
    scene.onFrame = (f) => {
      const b = bubbleRef.current;
      if (!b) return;
      const w = b.offsetWidth;
      const h = b.offsetHeight;
      const gap = f.headHalf + 16;
      if (f.mode === "top") side = "top";
      else {
        if (side === "top") side = "right";
        if (f.head.x > f.width / 2 + 60) side = "left";
        else if (f.head.x < f.width / 2 - 60) side = "right";
        if (side === "right" && f.head.x + gap + w > f.width - 4) side = "left";
        else if (side === "left" && f.head.x - gap - w < 4) side = "right";
      }
      if (b.dataset.side !== side) b.dataset.side = side;
      if (side === "top") {
        const x = clamp(f.top.x, w / 2 + 8, f.width - w / 2 - 8);
        b.style.transform = `translate3d(${x}px, ${Math.max(f.top.y, h + 10)}px, 0) translate(-50%, -100%)`;
        b.style.setProperty("--tail-x", `${f.top.x - x}px`);
      } else {
        const y = clamp(f.head.y - f.headHalf * 0.3, h / 2 + 6, f.height - h / 2 - 6);
        const x = side === "right" ? f.head.x + gap : f.head.x - gap;
        b.style.transform = `translate3d(${x}px, ${y}px, 0) translate(${side === "right" ? "0" : "-100%"}, -50%)`;
        b.style.setProperty("--tail-y", `${clamp(f.head.y - y, -h / 2 + 12, h / 2 - 12)}px`);
      }
    };

    const ro = new ResizeObserver(() => scene.resize());
    ro.observe(host);
    // Pausa quando sai da tela ou a aba fica oculta (economiza CPU/GPU).
    let visible = true;
    const sync = () => (visible && !document.hidden ? scene.start() : scene.stop());
    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      sync();
    });
    io.observe(host);
    document.addEventListener("visibilitychange", sync);
    sync();

    // Clique no robô: susto, pirueta e uma fala.
    const onCanvasMove = (e: PointerEvent) => (scene.canvas.style.cursor = scene.hit(e.clientX, e.clientY) ? "pointer" : "default");
    const onCanvasClick = (e: MouseEvent) => {
      if (!scene.hit(e.clientX, e.clientY)) return;
      scene.setExpression("surprised");
      scene.spin();
      window.setTimeout(() => say(Math.random() < 0.5 ? { text: pick(TICKLES), expression: "happy" } : { text: pick(FACTS), expression: "happy" }), 260);
    };
    scene.canvas.addEventListener("pointermove", onCanvasMove);
    scene.canvas.addEventListener("click", onCanvasClick);

    // Chegada: aceno + saudação + situação do modelo.
    const hello = window.setTimeout(() => {
      scene.wave(2.4);
      say({ text: greeting(), expression: "happy", hold: 1600, then: () => say(statusLine()) });
    }, 350);

    return () => {
      window.clearTimeout(hello);
      clearTimers();
      ro.disconnect();
      io.disconnect();
      document.removeEventListener("visibilitychange", sync);
      scene.dispose();
      sceneRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // --- Interação com o resto da página
  useEffect(() => {
    let hoverTimer = 0;
    let typingTimer = 0;
    let typedOnce = false;

    const wake = () => {
      lastActivity.current = Date.now();
      if (sleeping.current) {
        sleeping.current = false;
        sceneRef.current?.setExpression("neutral");
        say({ text: "Opa! Cochilei um pouquinho.", expression: "surprised", hold: 1400 });
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      sceneRef.current?.setPointer(e.clientX, e.clientY);
      wake();
    };

    const engage = (el: Element) => {
      if (engaged.current === el) return;
      engaged.current = el;
      window.clearTimeout(hoverTimer);
      // Pequena espera: passar o mouse rapidamente por vários itens não gera falatório.
      hoverTimer = window.setTimeout(() => {
        if (engaged.current !== el) return;
        sceneRef.current?.setFocus({ ...rectCenter(el), point: true, glide: true });
        const text = el.getAttribute("data-bit-say");
        if (text) say({ text, expression: "happy", hold: 2200 });
      }, 220);
    };
    const disengage = (el: Element) => {
      if (engaged.current !== el) return;
      engaged.current = null;
      window.clearTimeout(hoverTimer);
      sceneRef.current?.setFocus(null);
    };

    const onOver = (e: PointerEvent) => {
      const el = (e.target as Element | null)?.closest?.("[data-bit-say]");
      if (el) engage(el);
    };
    const onOut = (e: PointerEvent) => {
      const el = (e.target as Element | null)?.closest?.("[data-bit-say]");
      if (el && !el.contains(e.relatedTarget as Node | null)) disengage(el);
    };

    const onFocusIn = (e: FocusEvent) => {
      wake();
      const t = e.target as Element;
      const composer = t.closest?.("[data-bit-composer]");
      if (composer) {
        typedOnce = false;
        engaged.current = composer;
        sceneRef.current?.setFocus({ ...rectCenter(composer) });
        if (Date.now() > busyUntil.current - 800) say({ text: "Pode perguntar. Estou ouvindo!", expression: "happy", hold: 1600 });
        return;
      }
      const el = t.closest?.("[data-bit-say]");
      if (el && t.matches(":focus-visible")) engage(el);
    };
    const onFocusOut = (e: FocusEvent) => {
      const t = e.target as Element;
      const el = t.closest?.("[data-bit-composer]") ?? t.closest?.("[data-bit-say]");
      if (el && !el.contains(e.relatedTarget as Node | null)) disengage(el);
    };

    const onInput = (e: Event) => {
      wake();
      const composer = (e.target as Element).closest?.("[data-bit-composer]");
      if (!composer) return;
      const scene = sceneRef.current;
      scene?.nudge();
      scene?.setFocus({ ...rectCenter(composer) });
      if (!typedOnce) {
        typedOnce = true;
        say({ text: "Hmm, interessante…", expression: "thinking", hold: 1200 });
      }
      window.clearTimeout(typingTimer);
      typingTimer = window.setTimeout(() => {
        const value = (e.target as HTMLTextAreaElement).value?.trim();
        if (value) say({ text: "Quando quiser, é só apertar Enter.", expression: "happy", hold: 2000 });
      }, 1600);
    };

    const onKey = () => wake();

    // Troca de tema (o atributo data-theme muda no <html>).
    const mo = new MutationObserver(() => {
      sceneRef.current?.setPalette();
      const dark = document.documentElement.dataset.theme === "dark";
      say(dark ? { text: "Luzes apagadas. Meus olhos brilham mais assim.", expression: "happy" } : { text: "Luz acesa! Agora sim.", expression: "happy" });
    });
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    // Relógio interno: cochila sem atividade; de tempos em tempos conta uma curiosidade.
    let lastFact = Date.now();
    const tick = window.setInterval(() => {
      const scene = sceneRef.current;
      if (!scene || document.hidden) return;
      const now = Date.now();
      if (!sleeping.current && now - lastActivity.current > IDLE_SLEEP_MS) {
        sleeping.current = true;
        engaged.current = null;
        scene.setFocus(null);
        scene.setExpression("sleepy");
        say({ text: "Zzz…", expression: "sleepy", hold: 60_000 });
        return;
      }
      if (sleeping.current || engaged.current || now < busyUntil.current) return;
      if (now - lastFact > FACT_EVERY_MS) {
        lastFact = now;
        if (Math.random() < 0.35) scene.spin();
        say({ text: pick(FACTS), expression: Math.random() < 0.5 ? "happy" : "neutral" });
      }
    }, 1000);

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    document.addEventListener("pointerover", onOver);
    document.addEventListener("pointerout", onOut);
    document.addEventListener("focusin", onFocusIn);
    document.addEventListener("focusout", onFocusOut);
    document.addEventListener("input", onInput);
    document.addEventListener("keydown", onKey);
    return () => {
      window.clearTimeout(hoverTimer);
      window.clearTimeout(typingTimer);
      window.clearInterval(tick);
      mo.disconnect();
      window.removeEventListener("pointermove", onPointerMove);
      document.removeEventListener("pointerover", onOver);
      document.removeEventListener("pointerout", onOut);
      document.removeEventListener("focusin", onFocusIn);
      document.removeEventListener("focusout", onFocusOut);
      document.removeEventListener("input", onInput);
      document.removeEventListener("keydown", onKey);
    };
  }, [say]);

  // --- Mudança de status do modelo enquanto o Bit está na tela
  const prevStatus = useRef(status?.status);
  useEffect(() => {
    const prev = prevStatus.current;
    const cur = status?.status;
    prevStatus.current = cur;
    if (prev === undefined || prev === cur || !sceneRef.current) return;
    if (cur === "loaded") {
      sceneRef.current.spin();
      sceneRef.current.wave(1.6);
      say({ text: "Pronto! Cérebro carregado. Vamos conversar?", expression: "happy", then: () => pointAt("[data-bit-starters]") });
    } else if (cur === "loading") {
      say({ text: "Carregando… isso faz cócegas nos meus neurônios.", expression: "thinking" });
    } else if (cur === "error") {
      say({ text: "Ops, o carregamento falhou. Veja o aviso aqui embaixo.", expression: "surprised" });
    }
  }, [status?.status, say, pointAt]);

  return (
    <div className={cn("relative w-full select-none", className)}>
      <div ref={hostRef} className="absolute inset-0" />
      {!webgl ? (
        <div className="absolute inset-x-0 bottom-4 flex justify-center">
          <BitAvatar className="size-24" />
        </div>
      ) : null}
      {line ? (
        <div
          ref={bubbleRef}
          aria-hidden="true"
          data-side={webgl ? undefined : "top"}
          className={cn("pointer-events-none absolute left-0 top-0 z-10 max-w-[min(280px,calc(100%-16px))]", !webgl && "left-1/2 top-6 -translate-x-1/2")}
          style={webgl ? { transform: "translate3d(-9999px,0,0)" } : undefined}
        >
          <div key={line.id} className="bit-bubble">
            <span className="grid">
              <span className="invisible col-start-1 row-start-1">{line.text}</span>
              <span className="col-start-1 row-start-1">{typed}</span>
            </span>
          </div>
        </div>
      ) : null}
    </div>
  );
}
