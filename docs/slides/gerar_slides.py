"""Gera docs/slides/ALCHAT_ENGENHARIA_DE_IA.pptx com python-pptx.

Uso:  pip install python-pptx==1.0.2  &&  python docs/slides/gerar_slides.py

Todos os números dos gráficos foram medidos no ALCHAT (ver docs/DESENVOLVIMENTO_E_APRENDIZADOS.md).
Paleta inspirada numa placa de circuito: verde da máscara de solda, dourado dos pads, grafite.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.util import Emu, Inches, Pt

OUT = Path(__file__).with_name("ALCHAT_ENGENHARIA_DE_IA.pptx")

GREEN = RGBColor(0x1F, 0x5E, 0x3B)      # máscara de solda (dominante)
GREEN_D = RGBColor(0x14, 0x40, 0x28)    # fundo escuro
GREEN_T = RGBColor(0xE6, 0xEF, 0xE9)    # tinta clara para cartões
GOLD = RGBColor(0xD4, 0xA7, 0x2C)       # pads (destaque)
GOLD_T = RGBColor(0xF8, 0xEF, 0xD6)
INK = RGBColor(0x1F, 0x23, 0x28)        # texto
MUTED = RGBColor(0x5B, 0x64, 0x70)
GRAY = RGBColor(0x9A, 0xA2, 0xAB)
LINE = RGBColor(0xD5, 0xDB, 0xD8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEAD = "Cambria"
BODY = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
_count = 0


# --------------------------------------------------------------------------- helpers


def new_slide(dark: bool = False):
    global _count
    _count += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = GREEN_D if dark else WHITE
    if not dark:
        text(s, "ALCHAT · Engenharia de IA", 0.6, 7.0, 5, 0.3, 10, MUTED)
        text(s, str(_count), W - 1.1, 7.0, 0.5, 0.3, 10, MUTED, align=PP_ALIGN.RIGHT)
    return s


def text(slide, value, x, y, w, h, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = value if isinstance(value, list) else [value]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = line if isinstance(line, list) else [(line, {})]
        for chunk, opts in runs:
            r = p.add_run()
            r.text = chunk
            f = r.font
            f.name = opts.get("font", font)
            f.size = Pt(opts.get("size", size))
            f.bold = opts.get("bold", bold)
            f.italic = opts.get("italic", italic)
            f.color.rgb = opts.get("color", color)
        if i < len(lines) - 1:
            p.space_after = Pt(6)
    return tb


def bullets(slide, items, x, y, w, h, size=16, color=INK, gap=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.28))))
        pPr.set("indent", str(-Emu(Inches(0.28))))
        pPr.append(parse_xml(
            '<a:buClr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f'<a:srgbClr val="{GOLD}"/></a:buClr>'))
        pPr.append(parse_xml(
            '<a:buChar xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" char="■"/>'))
        p.space_after = Pt(gap)
        head, _, rest = item.partition("|")
        r = p.add_run()
        r.text = head
        r.font.size, r.font.name, r.font.color.rgb = Pt(size), BODY, color
        r.font.bold = bool(rest)
        if rest:
            r2 = p.add_run()
            r2.text = " " + rest
            r2.font.size, r2.font.name, r2.font.color.rgb = Pt(size), BODY, color
    return tb


def title(slide, value, sub=None, dark=False):
    text(slide, value, 0.6, 0.45, W - 1.2, 0.8, 32, WHITE if dark else INK, bold=True, font=HEAD)
    if sub:
        text(slide, sub, 0.6, 1.25, W - 1.2, 0.5, 16, GOLD_T if dark else MUTED)


def box(slide, x, y, w, h, fill=GREEN_T, line=None, radius=0.12, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sp.adjustments[0] = min(0.5, radius / min(w, h))
    sp.fill.solid()
    sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(1.25)
    sp.shadow.inherit = False
    return sp


def label(sp, value, size=14, color=INK, bold=False, align=PP_ALIGN.CENTER, font=BODY):
    tf = sp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = value if isinstance(value, list) else [value]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size if i == 0 else max(size - 3, 11))
        r.font.bold = bold if i == 0 else False
        r.font.name = font
        r.font.color.rgb = color


def arrow(slide, x1, y1, x2, y2, color=GRAY, width=1.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    c.line._get_or_add_ln().append(parse_xml(
        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
    return c


def stat(slide, x, y, w, big, small, color=GREEN, big_size=48, small_color=MUTED):
    text(slide, big, x, y, w, 0.85, big_size, color, bold=True, font=HEAD)
    text(slide, small, x, y + 0.9, w, 0.7, 14, small_color)


def chip(slide, x, y, w, h, caption="", body=GREEN, pin=GOLD, cap_size=20):
    """O motivo do deck: um circuito integrado com pinos."""
    pins = max(3, int(w / 0.35))
    for i in range(pins):
        px = x + 0.25 + i * (w - 0.5) / (pins - 1) - 0.06
        box(slide, px, y - 0.18, 0.12, 0.22, pin, radius=0.02, shape=MSO_SHAPE.RECTANGLE)
        box(slide, px, y + h - 0.04, 0.12, 0.22, pin, radius=0.02, shape=MSO_SHAPE.RECTANGLE)
    sp = box(slide, x, y, w, h, body, radius=0.15)
    dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.18), Inches(y + 0.18), Inches(0.16), Inches(0.16))
    dot.fill.solid()
    dot.fill.fore_color.rgb = pin
    dot.line.fill.background()
    if caption:
        label(sp, caption, cap_size, WHITE, bold=True, font=HEAD)
    return sp


def style_chart(chart, colors, legend=False, number_format='0.00', label_size=12, axis_size=12):
    chart.font.name = BODY
    chart.font.size = Pt(axis_size)
    chart.font.color.rgb = MUTED
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)
        chart.legend.font.color.rgb = INK
    plot = chart.plots[0]
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format
    dl.number_format_is_linked = False
    dl.font.size = Pt(label_size)
    dl.font.color.rgb = INK
    for s, c in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(axis_size)
    va.tick_labels.font.color.rgb = MUTED
    ca = chart.category_axis
    ca.format.line.color.rgb = LINE
    ca.tick_labels.font.size = Pt(axis_size)
    ca.tick_labels.font.color.rgb = INK
    return plot


def notes(slide, value):
    slide.notes_slide.notes_text_frame.text = value


# --------------------------------------------------------------------------- 1. capa

s = new_slide(dark=True)
text(s, "ALCHAT", 0.8, 1.6, 7, 1.3, 72, WHITE, bold=True, font=HEAD)
text(s, "Engenharia de IA na prática", 0.8, 2.95, 7, 0.6, 28, GOLD, font=HEAD)
text(s, "Um laboratório local de LLM, do token ao deploy, com o Qwen3-0.6B rodando numa CPU de notebook",
     0.8, 3.7, 6.4, 1.0, 18, GREEN_T)
text(s, "Dezembro de 2026", 0.8, 6.4, 4, 0.4, 14, GRAY)
chip(s, 8.3, 2.3, 3.8, 2.6, ["Qwen3", "0.6B · CPU"], body=GREEN, cap_size=30)
notes(s, "Abertura. O ALCHAT é um ChatGPT local construído para aprender engenharia de IA com números reais, "
         "numa máquina comum: Ryzen 7 5700U, 12 GB de RAM, sem GPU. Tudo o que aparece nos próximos slides foi "
         "executado e medido nessa máquina, ou está marcado como preparado.")

# --------------------------------------------------------------------------- 2. objetivo

s = new_slide()
title(s, "Objetivo: um ChatGPT local para aprender IA de verdade",
      "Sem respostas simuladas, sem métricas inventadas, sem esconder os limites do hardware")
stat(s, 0.6, 2.2, 3.6, "596 M", "parâmetros no Qwen3-0.6B, contados camada a camada")
stat(s, 4.4, 2.2, 3.6, "0 GPU", "Ryzen 7 5700U com 12 GB de RAM: tudo roda em CPU")
stat(s, 8.2, 2.2, 4.5, "38 aulas", "explicam cada peça do sistema com o código e as medidas reais")
card = box(s, 0.6, 4.3, 12.1, 2.35, GREEN_T)
bullets(s, [
    "Chat com streaming,|gerenciamento de modelos, datasets, treino LoRA, avaliação, RAG e métricas",
    "Pesos originais intocados:|o fine-tuning gera um adaptador separado",
    "Treino opcional e nunca automático:|o mesmo código roda em CPU ou numa GPU alugada",
    "Executado, testado ou preparado:|cada entrega diz em qual estado está",
], 0.95, 4.55, 11.4, 2.0, size=16)
notes(s, "O pedido original: um laboratório para entender o ciclo completo de um sistema de LLM. As regras que "
         "guiaram o projeto estão no cartão: nada de respostas falsas e nenhum número que não tenha sido medido.")

# --------------------------------------------------------------------------- 3. arquitetura

s = new_slide()
title(s, "Arquitetura: seis serviços e um pacote de treino")
b = box(s, 0.6, 2.9, 2.2, 1.1, GREEN_T); label(b, ["Navegador", "React + Vite"], 15, INK, True)
b = box(s, 3.6, 2.9, 2.6, 1.1, GREEN); label(b, ["Backend", "FastAPI"], 16, WHITE, True)
b = box(s, 7.0, 1.7, 2.6, 1.0, GREEN_T); label(b, ["ModelManager", "um modelo por vez"], 14, INK, True)
b = box(s, 10.4, 1.7, 2.3, 1.0, GOLD_T); label(b, ["Qwen3-0.6B", "+ adaptador LoRA"], 14, INK, True)
b = box(s, 7.0, 3.0, 1.7, 0.85, GREEN_T); label(b, "MySQL", 15, INK, True)
b = box(s, 8.9, 3.0, 1.7, 0.85, GREEN_T); label(b, "Qdrant", 15, INK, True)
b = box(s, 3.6, 4.9, 2.6, 0.95, GREEN_T); label(b, ["Redis", "fila RQ"], 15, INK, True)
b = box(s, 7.0, 4.9, 2.6, 0.95, GREEN); label(b, ["Worker", "treino, avaliação, ingestão"], 14, WHITE, True)
b = box(s, 10.4, 4.9, 2.3, 0.95, GOLD_T); label(b, ["alchat_training", "LoRA, avaliação"], 14, INK, True)
arrow(s, 2.8, 3.45, 3.6, 3.45, GREEN)
arrow(s, 6.2, 3.2, 7.0, 2.3, GREEN)
arrow(s, 9.6, 2.2, 10.4, 2.2, GREEN)
arrow(s, 6.2, 3.45, 7.0, 3.45)
arrow(s, 4.9, 4.0, 4.9, 4.9)
arrow(s, 6.2, 5.37, 7.0, 5.37)
arrow(s, 9.6, 5.37, 10.4, 5.37)
arrow(s, 11.55, 4.9, 11.55, 2.7, GOLD)
text(s, "SSE: tokens em tempo real", 0.6, 4.2, 2.6, 0.5, 12, MUTED)
text(s, "o adaptador volta ao chat", 11.7, 3.5, 1.1, 0.9, 12, MUTED)
text(s, "Só frontend e backend publicam portas, e apenas em 127.0.0.1", 0.6, 6.3, 12, 0.4, 14, MUTED, italic=True)
notes(s, "A API nunca treina: ela grava o pedido no MySQL e enfileira no Redis. O worker roda o pacote "
         "alchat_training, que é independente e também roda numa GPU na nuvem. O adaptador gerado volta ao "
         "ModelManager e pode ser carregado no chat.")

# --------------------------------------------------------------------------- 4. stack

s = new_slide()
title(s, "Stack: ferramentas maduras, versões fixadas")
cols = [
    ("Backend", ["FastAPI", "Pydantic 2", "SQLAlchemy 2", "Alembic", "pytest"]),
    ("Machine Learning", ["PyTorch 2.6 (CPU)", "Transformers", "PEFT", "TRL", "Sentence Transformers"]),
    ("Dados", ["MySQL 8.4", "Redis 7 + RQ", "Qdrant 1.14"]),
    ("Frontend", ["React", "TypeScript", "Vite", "Tailwind 4.3.5", "TanStack Query"]),
    ("Infraestrutura", ["Docker Compose", "nginx", "Ollama (opcional)"]),
]
cw = (W - 1.2 - 4 * 0.3) / 5
for i, (head, items) in enumerate(cols):
    x = 0.6 + i * (cw + 0.3)
    hb = box(s, x, 1.8, cw, 0.8, GREEN if i % 2 == 0 else GREEN_D)
    label(hb, head, 17, WHITE, True, font=HEAD)
    box(s, x, 2.75, cw, 2.75, GREEN_T)
    bullets(s, items, x + 0.25, 3.0, cw - 0.4, 2.5, size=15, gap=10)
notes(s, "Cada coluna tem uma aula. Um detalhe real: o build do frontend quebrou porque o plugin do Tailwind 4.0.0 "
         "puxava subpacotes 4.3.5. A correção foi fixar as versões exatas.")

# --------------------------------------------------------------------------- 5. como uma LLM funciona

s = new_slide()
title(s, "Uma LLM prevê o próximo token, um de cada vez",
      "Tokenização real feita pelo tokenizer do Qwen3 (151.669 entradas)")
rows = [
    ("Português · 11 tokens", ['O', ' AL', 'CHAT', ' é', ' um', ' labor', 'atório', ' local', ' de', ' IA', '.']),
    ("Inglês · 9 tokens", ['The', ' AL', 'CHAT', ' is', ' a', ' local', ' AI', ' lab', '.']),
]
y = 2.1
for cap, toks in rows:
    text(s, cap, 0.6, y, 4, 0.4, 14, MUTED)
    x = 0.6
    for t in toks:
        w = 0.36 + 0.13 * len(t)
        b = box(s, x, y + 0.45, w, 0.6, GREEN_T if t.strip() not in ("labor", "atório") else GOLD_T, radius=0.08)
        label(b, t.replace(" ", "·"), 15, INK, font=BODY)
        x += w + 0.12
    y += 1.45
text(s, "“·” marca o espaço que faz parte do token. “laboratório” vira dois pedaços; em inglês, “lab” é um só.",
     0.6, 5.05, 12, 0.4, 13, MUTED, italic=True)
steps = ["Texto → tokens", "Rede calcula P(próximo token)", "Sorteia um token", "Anexa e repete"]
for i, st in enumerate(steps):
    b = box(s, 0.6 + i * 3.1, 5.7, 2.7, 0.8, GREEN if i == 1 else GREEN_T)
    label(b, st, 15, WHITE if i == 1 else INK, True)
    if i < 3:
        arrow(s, 3.3 + i * 3.1, 6.1, 3.7 + i * 3.1, 6.1)
notes(s, "O modelo não entende palavras, entende tokens. Português custa mais tokens que inglês (numa frase maior "
         "medimos 22 contra 13), e isso significa mais tempo e mais contexto ocupado. Aulas 01, 02 e 06.")

# --------------------------------------------------------------------------- 6. transformer

s = new_slide()
title(s, "O Transformer do Qwen3: 28 blocos iguais empilhados")
layers = [
    ("Embedding · 151.936 × 1.024", GOLD_T, INK),
    ("RMSNorm", GREEN_T, INK),
    ("Atenção GQA · 16 cabeças Q, 8 KV · RoPE", GREEN, WHITE),
    ("RMSNorm", GREEN_T, INK),
    ("Feed-forward SwiGLU · 1.024 → 3.072 → 1.024", GREEN, WHITE),
    ("RMSNorm final + saída (pesos do embedding)", GOLD_T, INK),
]
y = 1.75
for i, (name, fill, fg) in enumerate(layers):
    b = box(s, 0.9, y, 6.2, 0.62, fill)
    label(b, name, 15, fg, True)
    if i < len(layers) - 1:
        arrow(s, 4.0, y + 0.62, 4.0, y + 0.82)
    y += 0.82
frame = box(s, 0.6, 2.5, 6.8, 3.15, WHITE, line=GOLD, radius=0.15)
frame.fill.background()
text(s, "× 28", 7.55, 3.75, 1.0, 0.6, 26, GOLD, bold=True, font=HEAD)
stat(s, 9.0, 1.8, 3.8, "15,7 M", "parâmetros em cada bloco")
stat(s, 9.0, 3.4, 3.8, "155,6 M", "na tabela de embeddings, compartilhada com a saída")
stat(s, 9.0, 5.0, 3.8, "596,0 M", "no total: 28 × 15,7 M + 155,6 M")
notes(s, "Cada bloco tem atenção (os tokens se olham) e feed-forward (cada token é processado sozinho). "
         "GQA: 16 cabeças de consulta dividem 8 cabeças de chave e valor, o que corta o KV cache pela metade. "
         "Aulas 04, 05 e 09.")

# --------------------------------------------------------------------------- 7. embeddings

s = new_slide()
title(s, "Embeddings transformam significado em geometria",
      "Similaridade de cosseno com “Como faço para treinar um adaptador LoRA?” (MiniLM, 384 dimensões)")
cd = CategoryChartData()
cd.categories = ["Pão de queijo (outro assunto)", "Mesma estrutura, outro tema", "Negação da frase",
                 "Paráfrase em português", "Tradução para o inglês"]
cd.add_series("Cosseno", (-0.035, 0.243, 0.557, 0.655, 0.951))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.9), Inches(8.2), Inches(4.8), cd)
plot = style_chart(gf.chart, [GREEN], number_format='0.000;-0.000', axis_size=13, label_size=13)
gf.chart.has_title = False
plot.series[0].invert_if_negative = False
gf.chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
plot.gap_width = 60
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
gf.chart.value_axis.minimum_scale, gf.chart.value_axis.maximum_scale = -0.2, 1.0
pt = plot.series[0].points[4]
pt.format.fill.solid(); pt.format.fill.fore_color.rgb = GOLD
b = box(s, 9.2, 2.1, 3.5, 4.2, GREEN_T)
text(s, ["A tradução fica mais perto que a paráfrase:", "o modelo é multilíngue.", "",
         "A negação ainda parece próxima:", "embeddings capturam tema, não lógica.", "",
         "Pares aleatórios: média 0,000, desvio 0,05."], 9.45, 2.35, 3.0, 3.8, 15, INK)
notes(s, "Esses valores foram medidos com o modelo de embedding do RAG. A lição prática: a busca vetorial "
         "acha textos do mesmo assunto, mas não distingue “faça” de “não faça”. Aula 03.")

# --------------------------------------------------------------------------- 8. fluxo de inferência

s = new_slide()
title(s, "Fluxo de inferência: da pergunta ao último token",
      "Medido num chat com RAG: prompt de 692 tokens, 57 tokens gerados, bf16")
steps = [("Pergunta", "navegador envia POST"), ("Histórico", "MySQL"), ("RAG", "busca no Qdrant"),
         ("Contexto", "orçamento de tokens"), ("Prefill", "lê o prompt inteiro"), ("Decode", "um token por vez"),
         ("SSE", "tokens na tela"), ("Métricas", "inference_logs")]
bw = (W - 1.2 - 7 * 0.22) / 8
for i, (a, bb) in enumerate(steps):
    x = 0.6 + i * (bw + 0.22)
    hot = a in ("Prefill", "Decode")
    sp = box(s, x, 2.3, bw, 1.35, GOLD_T if hot else GREEN_T)
    label(sp, [a, bb], 15, INK, True)
    text(s, str(i + 1), x, 1.9, bw, 0.35, 13, MUTED, align=PP_ALIGN.CENTER)
    if i < 7:
        arrow(s, x + bw, 2.97, x + bw + 0.22, 2.97)
stat(s, 0.6, 4.6, 3.6, "43–48 s", "até o primeiro token (prefill de 692 tokens)", color=GOLD)
stat(s, 4.6, 4.6, 3.6, "3,5 tok/s", "na geração com esse contexto")
stat(s, 8.6, 4.6, 4.1, "60–64 s", "resposta completa, em três execuções")
notes(s, "O tempo até o primeiro token é quase todo prefill: o modelo processa o prompt inteiro antes de gerar. "
         "Com RAG, o prompt cresce, e esse tempo domina. A geração em si é rápida em comparação. Aulas 22 e 25.")

# --------------------------------------------------------------------------- 9. desempenho em CPU

s = new_slide()
title(s, "Desempenho em CPU: tudo medido antes de virar padrão")
stat(s, 0.6, 1.8, 3.8, "280 s → 3,6 s", "carga do modelo: pesos num volume Docker nomeado e em bf16", big_size=36)
stat(s, 0.6, 3.4, 3.8, "1,14 → 6,3", "tokens/s em respostas curtas: bf16 e 2 threads", big_size=36)
text(s, ["O bf16 lê metade dos bytes: ganha na geração.",
         "Mas o Zen 2 não multiplica bf16 em hardware: perde no prefill."], 0.6, 5.1, 4.2, 1.4, 15, INK)
cd = CategoryChartData()
cd.categories = ["Prefill (692 tokens)", "Geração com esse contexto"]
cd.add_series("bf16", (692 / 73.3, 2.66))
cd.add_series("fp32", (692 / 25.9, 1.79))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5.2), Inches(1.7), Inches(7.5), Inches(5.0), cd)
gf.chart.has_title = True
gf.chart.chart_title.text_frame.text = "Tokens por segundo, worker com 2 threads"
gf.chart.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
gf.chart.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = INK
plot = style_chart(gf.chart, [GREEN, GOLD], legend=True, number_format='0.0', axis_size=13, label_size=13)
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.gap_width, plot.overlap = 80, -10
notes(s, "A maior descoberta de desempenho do projeto. Prefill é limitado por cálculo; decode, por memória. "
         "bf16 continua o padrão para conversas curtas; para RAG e históricos longos, fp32 responde antes. "
         "Aulas 07 e 12.")

# --------------------------------------------------------------------------- 10. pipeline de treino

s = new_slide()
title(s, "Pipeline de treino: do JSONL ao adaptador avaliado",
      "Job real: 24 exemplos de treino, 6 de validação, LoRA r=16, 4 épocas, 12 min 10 s em CPU")
steps = ["Dataset JSONL", "Validação", "Versão com checksum", "Máscara da loss", "LoRA no worker",
         "Checkpoint por época", "Adaptador 39 MB"]
for i, st in enumerate(steps):
    y = 1.95 + i * 0.68
    b = box(s, 0.6, y, 4.2, 0.52, GREEN if i == 4 else GREEN_T)
    label(b, f"{i + 1}  {st}", 15, WHITE if i == 4 else INK, True, align=PP_ALIGN.LEFT)
cd = CategoryChartData()
cd.categories = ["Época 1", "Época 2", "Época 3", "Época 4"]
cd.add_series("eval_loss", (2.437, 2.404, 2.463, 2.482))
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(5.4), Inches(1.9), Inches(7.3), Inches(4.0), cd)
gf.chart.has_title = True
gf.chart.chart_title.text_frame.text = "Loss na validação por época"
gf.chart.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
plot = style_chart(gf.chart, [GREEN], number_format='0.000', axis_size=13, label_size=13)
plot.data_labels.position = XL_LABEL_POSITION.ABOVE
ser = plot.series[0]
ser.format.line.color.rgb = GREEN
ser.format.line.width = Pt(2.5)
ser.smooth = False
ser.marker.size = 9
ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = GREEN
best = ser.points[1]
best.marker.format.fill.solid(); best.marker.format.fill.fore_color.rgb = GOLD
best.marker.size = 13
gf.chart.value_axis.minimum_scale, gf.chart.value_axis.maximum_scale = 2.35, 2.52
text(s, "O melhor ponto foi a época 2. Depois, o modelo começou a decorar o treino (overfitting).",
     5.4, 6.05, 7.3, 0.6, 15, INK)
notes(s, "A máscara da loss garante que o modelo só aprende com os tokens da resposta, não com a pergunta. "
         "A curva de validação mostra overfitting a partir da época 3: com poucos dados, 2 a 3 épocas bastam. "
         "Aulas 16 a 20.")

# --------------------------------------------------------------------------- 11. LoRA

s = new_slide()
title(s, "LoRA: treinar 1,67% sem tocar nos pesos originais")
wq = box(s, 0.9, 2.1, 3.0, 3.0, RGBColor(0xE3, 0xE6, 0xE9), radius=0.06)
label(wq, ["W", "1.024 × 1.024", "congelado"], 26, MUTED, True, font=HEAD)
text(s, "+", 4.15, 3.2, 0.5, 0.8, 36, INK, bold=True, font=HEAD)
bm = box(s, 4.9, 2.1, 0.45, 3.0, GREEN, radius=0.06)
text(s, "B", 4.9, 5.2, 0.45, 0.4, 18, GREEN, bold=True, align=PP_ALIGN.CENTER, font=HEAD)
text(s, "×", 5.55, 3.2, 0.5, 0.8, 30, INK, bold=True, font=HEAD)
am = box(s, 6.2, 3.38, 3.0, 0.45, GREEN, radius=0.06)
text(s, "A", 6.2, 3.95, 3.0, 0.4, 18, GREEN, bold=True, align=PP_ALIGN.CENTER, font=HEAD)
text(s, "1.024 × 16 e 16 × 1.024, treináveis", 4.9, 5.7, 4.5, 0.4, 13, MUTED)
text(s, [[("W′ = W + (α / r) · B · A", {"font": HEAD, "size": 22, "bold": True})]], 0.9, 6.0, 8, 0.6, 22, INK)
stat(s, 9.9, 1.8, 3.0, "10,1 M", "parâmetros treináveis (r=16, 7 módulos × 28 camadas)")
stat(s, 9.9, 3.4, 3.0, "39 MB", "o adaptador inteiro, contra 1,19 GB do modelo")
stat(s, 9.9, 5.0, 3.0, "1,67%", "do total de parâmetros")
notes(s, "Em vez de mudar W, aprendemos duas matrizes finas cujo produto é uma correção de posto baixo. "
         "O modelo base continua intacto, e vários adaptadores podem conviver. QLoRA (base em 4 bits) está "
         "preparado, mas exige GPU e não foi executado. Aula 18.")

# --------------------------------------------------------------------------- 12. RAG

s = new_slide()
title(s, "RAG: o trecho certo foi recuperado, mas em 3º lugar",
      "Pergunta sobre trazer o adaptador da GPU de volta; documento de 4.963 caracteres em 9 trechos")
flow = ["Upload", "Trechos de 800 caracteres", "Embeddings 384-d", "Qdrant", "Busca top-4 ≥ 0,35", "Prompt com [1] [2] [3]"]
for i, st in enumerate(flow):
    y = 1.95 + i * 0.74
    b = box(s, 0.6, y, 3.9, 0.56, GREEN_T)
    label(b, st, 15, INK, True)
    if i < len(flow) - 1:
        arrow(s, 2.55, y + 0.56, 2.55, y + 0.74)
cd = CategoryChartData()
cd.categories = ["Trecho 6 (com a resposta)", "Trecho 7", "Trecho 0 (introdução)"]
cd.add_series("Score", (0.565, 0.601, 0.646))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(5.0), Inches(1.9), Inches(7.7), Inches(3.0), cd)
plot = style_chart(gf.chart, [GREEN], number_format='0.000', axis_size=13, label_size=13)
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.gap_width = 55
gf.chart.has_title = False
gf.chart.value_axis.minimum_scale, gf.chart.value_axis.maximum_scale = 0.0, 0.8
p0 = plot.series[0].points[0]
p0.format.fill.solid(); p0.format.fill.fore_color.rgb = GOLD
b = box(s, 5.0, 5.15, 7.7, 1.45, GOLD_T)
text(s, ["A introdução repete as palavras da pergunta e ganhou da resposta.",
         "O modelo usou o trecho só em parte e não citou a fonte. Próximo passo: um reranker."],
     5.3, 5.3, 7.2, 1.2, 15, INK)
notes(s, "RAG tem duas partes que falham de formas diferentes: o retriever (achou o trecho?) e o gerador "
         "(usou o trecho?). Aqui o retriever acertou parcialmente e o gerador de 0.6B falhou na citação. Aula 29.")

# --------------------------------------------------------------------------- 13. Docker

s = new_slide()
title(s, "Docker: onde os pesos ficam muda tudo")
svc = [("backend", "4 GB"), ("worker", "5 GB"), ("frontend", "nginx"), ("mysql", "768 MB"),
       ("redis", "256 MB"), ("qdrant", "vetores"), ("ollama", "perfil opcional")]
for i, (n, m) in enumerate(svc):
    r, c = divmod(i, 2)
    b = box(s, 0.6 + c * 2.25, 1.85 + r * 1.0, 2.05, 0.8, GREEN_T if n != "ollama" else WHITE,
            line=None if n != "ollama" else GRAY)
    label(b, [n, m], 15, INK, True)
text(s, "Limite de memória por serviço; healthchecks definem a ordem de subida.", 0.6, 5.95, 4.4, 0.8, 13, MUTED)
cd = CategoryChartData()
cd.categories = ["Pasta do Windows (fp32)", "Volume nomeado (fp32)", "Volume nomeado (bf16)"]
cd.add_series("Segundos", (118, 10.6, 3.6))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5.4), Inches(1.7), Inches(7.3), Inches(4.6), cd)
gf.chart.has_title = True
gf.chart.chart_title.text_frame.text = "Tempo para carregar o modelo (s)"
gf.chart.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
plot = style_chart(gf.chart, [GREEN], number_format='0.0', axis_size=13, label_size=13)
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.gap_width = 70
p0 = plot.series[0].points[0]
p0.format.fill.solid(); p0.format.fill.fore_color.rgb = GOLD
text(s, "No Windows, ler 1,5 GB através da pasta montada passa por uma camada de compartilhamento lenta.",
     5.4, 6.4, 7.3, 0.5, 13, MUTED, italic=True)
notes(s, "Volume nomeado fica dentro da VM do Docker, em ext4: 11 vezes mais rápido que a pasta do Windows. "
         "Adaptadores (39 MB) ficam em pasta montada, para o usuário poder vê-los e copiá-los. Aula 30.")

# --------------------------------------------------------------------------- 14. fluxo de dados

s = new_slide()
title(s, "Fluxo de dados: cada informação no armazenamento certo")
rows = [
    ("Dado", "Onde fica", "Por quê"),
    ("Conversas, mensagens, jobs, métricas", "MySQL", "relacional, transações, consultas"),
    ("Fila de jobs e sinal de cancelamento", "Redis", "rápido, efêmero, RQ"),
    ("Vetores dos documentos", "Qdrant", "busca por similaridade"),
    ("Pesos originais do Qwen3", "Volume Docker models_data", "leitura rápida, nunca alterados"),
    ("Adaptadores e checkpoints", "Pasta training/", "visíveis e copiáveis pelo usuário"),
    ("Uploads e snapshots de datasets", "Pasta storage/", "arquivo salvo pelo SHA-256"),
]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.6), Inches(1.8), Inches(12.1), Inches(4.6)).table
for j, wv in enumerate((4.6, 3.4, 4.1)):
    tbl.columns[j].width = Inches(wv)
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = GREEN if i == 0 else (GREEN_T if i % 2 else WHITE)
        cell.margin_left = cell.margin_right = Inches(0.15)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.text = val
        r = tf.paragraphs[0].runs[0]
        r.font.size = Pt(15)
        r.font.name = BODY
        r.font.bold = i == 0 or j == 1
        r.font.color.rgb = WHITE if i == 0 else INK
notes(s, "Uma regra que surgiu de um bug: o registro vai para o MySQL e é confirmado antes de o job ir para "
         "o Redis. E os vetores do Qdrant são apagados junto com o documento, inclusive se a exclusão acontece "
         "no meio da ingestão.")

# --------------------------------------------------------------------------- 15. banco de dados

s = new_slide()
title(s, "Banco de dados: 16 tabelas em seis grupos")
groups = [
    ("Chat", ["users", "conversations", "messages", "app_settings"]),
    ("Datasets", ["datasets", "dataset_records", "dataset_versions"]),
    ("Treino e modelos", ["registered_models", "training_jobs", "training_metrics", "job_logs"]),
    ("Avaliação", ["evaluations", "evaluation_results"]),
    ("RAG", ["rag_documents"]),
    ("Operação", ["inference_logs", "audit_logs"]),
]
gw, gh = 3.85, 2.35
for i, (g, tabs) in enumerate(groups):
    r, c = divmod(i, 3)
    x, y = 0.6 + c * (gw + 0.3), 1.8 + r * (gh + 0.3)
    hb = box(s, x, y, gw, 0.55, GREEN if r == 0 else GREEN_D)
    label(hb, g, 16, WHITE, True, font=HEAD)
    box(s, x, y + 0.6, gw, gh - 0.6, GREEN_T)
    text(s, tabs, x + 0.3, y + 0.75, gw - 0.5, gh - 0.8, 15, INK, font=BODY)
notes(s, "Destaques: dataset_versions é imutável e tem checksum, para todo treino ser reproduzível. "
         "inference_logs guarda só números (tempos, tokens), nunca o texto. audit_logs registra ações "
         "administrativas. Aula 26.")

# --------------------------------------------------------------------------- 16. Redis e workers

s = new_slide()
title(s, "Redis e workers: o trabalho pesado sai da API")
seq = [("API", "grava o job e faz commit"), ("Redis", "fila com id training-{id}"), ("Worker", "pega o job"),
       ("Treino", "progresso no MySQL"), ("Tela", "acompanha por polling")]
for i, (a, bb) in enumerate(seq):
    x = 0.6 + i * 2.52
    sp = box(s, x, 1.95, 2.2, 1.3, GREEN if i in (0, 2) else GREEN_T)
    label(sp, [a, bb], 16, WHITE if i in (0, 2) else INK, True)
    if i < 4:
        arrow(s, x + 2.2, 2.6, x + 2.52, 2.6)
b = box(s, 0.6, 3.75, 5.9, 2.1, GREEN_T)
text(s, [[("Cancelamento cooperativo", {"bold": True, "font": HEAD, "size": 18})],
         "A API grava a chave cancel:training:{id} no Redis.",
         "O treino confere a chave a cada passo e para de forma limpa, salvando o estado."],
     0.9, 3.95, 5.4, 2.4, 15, INK)
b = box(s, 6.8, 3.75, 5.9, 2.1, GOLD_T)
text(s, [[("Bug real: “Avaliação não existe”", {"bold": True, "font": HEAD, "size": 18})],
         "O job era enfileirado antes do commit, e o worker, mais rápido, não achava a linha.",
         "Correção (ADR-009): commit primeiro, fila depois. Se o Redis falhar, o job vira “failed” com o motivo."],
     7.1, 3.95, 5.4, 2.4, 15, INK)
notes(s, "Treino e avaliação levam minutos; uma requisição HTTP não pode esperar isso. A fila resolve, mas "
         "introduz concorrência entre a API e o worker, e o bug do cartão dourado é o exemplo clássico. Aula 27.")

# --------------------------------------------------------------------------- 17. avaliação

s = new_slide()
title(s, "Avaliação: o adaptador aprendeu o formato, não os fatos",
      "6 prompts do conjunto estilo-alchat, mesmas condições para base e adaptador")
rows = [("Métrica", "Base", "Adaptador"),
        ("Formato esperado (score automático)", "0,611", "1,000"),
        ("Perplexidade nas respostas de referência", "25,56", "12,20"),
        ("Consistência entre amostras", "0,393", "0,389"),
        ("Latência média", "15,8 s", "12,7 s"),
        ("Tokens por segundo", "4,93", "3,89")]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.6), Inches(1.9), Inches(7.6), Inches(4.2)).table
for j, wv in enumerate((4.4, 1.6, 1.6)):
    tbl.columns[j].width = Inches(wv)
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = GREEN if i == 0 else (GREEN_T if i % 2 else WHITE)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.text = val
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
        r = p.runs[0]
        r.font.size, r.font.name = Pt(15), BODY
        r.font.bold = i == 0
        r.font.color.rgb = WHITE if i == 0 else INK
stat(s, 8.8, 1.9, 3.9, "3 de 6", "respostas do adaptador com erro factual, como dropout de “um por cento de tokens”",
     color=GOLD, big_size=54)
stat(s, 8.8, 4.3, 3.9, "1 de 6", "respostas do modelo base presas em repetição", color=GREEN, big_size=54)
notes(s, "Métricas automáticas medem forma. Só a leitura humana pegou os erros factuais. As notas humanas "
         "ficam em branco até alguém avaliar: o sistema não inventa esse número. Aula 21.")

# --------------------------------------------------------------------------- 18. roadmap

s = new_slide()
title(s, "Roadmap: do laboratório a um serviço")
phases = [
    ("Feito", GREEN, WHITE, ["Chat com streaming", "Treino LoRA em CPU", "RAG e avaliação", "Dashboard e 43 testes"]),
    ("Próximo", GREEN_T, INK, ["Reranker no RAG", "Guardrail de citações", "dtype pelo tamanho do prompt"]),
    ("Com GPU", GOLD_T, INK, ["Treino com mais dados", "QLoRA", "vLLM com batching contínuo"]),
    ("Depois", WHITE, INK, ["Agente ReAct", "Servidor MCP", "Memória de longo prazo"]),
]
pw = (W - 1.2 - 3 * 0.3) / 4
for i, (ph, fill, fg, items) in enumerate(phases):
    x = 0.6 + i * (pw + 0.3)
    hb = box(s, x, 1.9, pw, 0.8, fill, line=GRAY if fill == WHITE else None)
    label(hb, ph, 18, fg, True, font=HEAD)
    if i < 3:
        arrow(s, x + pw, 2.3, x + pw + 0.3, 2.3)
    bullets(s, items, x + 0.1, 3.0, pw - 0.2, 2.4, size=16, gap=12)
b = box(s, 0.6, 5.55, 12.1, 0.95, GREEN_T)
text(s, "Só a primeira coluna foi executada e verificada nesta máquina. O treino em GPU está preparado (tutorial, configurações e dependências), mas não foi executado.", 0.9, 5.7, 11.5, 0.7, 15, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Apenas a primeira coluna está pronta e verificada. O treino em GPU está preparado (tutorial, "
         "configurações, dependências), mas não foi executado nesta máquina. Aula 38.")

# --------------------------------------------------------------------------- 19. conclusões

s = new_slide(dark=True)
title(s, "O que este projeto ensina", dark=True)
lessons = [
    ("Meça antes de otimizar", "O maior ganho (118 s → 3,6 s) veio de onde os pesos estavam, não do modelo."),
    ("Fine-tuning dá forma; RAG dá fatos", "24 exemplos bastaram para o formato e não evitaram erros."),
    ("Leia as respostas", "Perplexidade caiu pela metade e metade das respostas ainda errou fatos."),
    ("Diga o que não foi feito", "Executado, testado e preparado são estados diferentes, e cada um é declarado."),
]
for i, (h, d) in enumerate(lessons):
    r, c = divmod(i, 2)
    x, y = 0.6 + c * 6.2, 1.8 + r * 2.35
    b = box(s, x, y, 5.9, 2.0, GREEN)
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.3), Inches(y + 0.35), Inches(0.22), Inches(0.22))
    dot.fill.solid(); dot.fill.fore_color.rgb = GOLD; dot.line.fill.background()
    text(s, h, x + 0.7, y + 0.22, 5.0, 0.5, 20, WHITE, bold=True, font=HEAD)
    text(s, d, x + 0.7, y + 0.85, 5.0, 1.0, 16, GREEN_T)
text(s, "Aulas, glossário e trilha de exercícios em docs/lessons/", 0.6, 6.65, 8, 0.4, 14, GOLD_T)
notes(s, "Encerramento. Peça para a turma escolher um dos projetos finais da trilha de exercícios. "
         "Todos exigem a mesma disciplina do projeto: números medidos e limites declarados.")

prs.save(OUT)
print(f"{OUT} — {len(prs.slides)} slides")
