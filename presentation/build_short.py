"""Build the SHORT (10-slide, 4-speaker) final deck from the proposal deck, keeping its look.

    python presentation/build_short.py SRC.pptx OUT.pptx   (build_deck.py makes the 29-slide backup)

Keeps the proposal's background slides, drops the ones that no longer fit (LLaVA walkthrough, timeline), and adds
results slides in the same style: white background, Helvetica Neue, 32 pt titles, outlined rounded cards, one black card
for emphasis, gray 12 pt footnotes. Anything still running is a dashed box marked PENDING.
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SRC, OUT = sys.argv[1], sys.argv[2]
ROOT = Path(__file__).resolve().parents[1]
FONT = "Helvetica Neue"
BLACK, WHITE, GRAY, LIGHT, MID = "000000", "FFFFFF", "555555", "CBCBCB", "8C8C8C"
FOOT = "Jailbreaking with frames · CSCE 477 · "

prs = Presentation(SRC)
orig = list(prs.slides)


def rgb(h):
    return RGBColor.from_string(h)


def new_slide():
    s = prs.slides.add_slide(prs.slide_layouts[0])
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(WHITE)
    return s


def text(s, x, y, w, h, paras, size=14, color=BLACK, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT, spacing=1.2, after=0, name=None):
    """paras: list of paragraphs; a paragraph is a string or a list of (text, {'bold':..,'color':..,'size':..,'italic':..}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", False)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def title(s, t):
    text(s, 0.89, 0.89, 11.9, 0.52, [t], 32, spacing=1.1, name="Title")


def footer(s):
    text(s, 0.89, 6.82, 11.9, 0.26, [FOOT + "0"], 12, GRAY, name="Footer")


def foot_refs(s, y, refs):
    text(s, 0.89, y, 11.9, 0.22 * len(refs) + 0.05, refs, 12, GRAY, spacing=1.1)


def nostyle(shape):
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


def box(s, x, y, w, h, dark=False):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = 0.03692
    if dark:
        b.fill.solid()
        b.fill.fore_color.rgb = rgb(BLACK)
    else:
        b.fill.background()
    b.line.color.rgb = rgb(BLACK)
    b.line.width = Pt(1)
    b.shadow.inherit = False
    nostyle(b)
    return b


def card(s, x, y, w, h, head, body, dark=False, body_size=14, head_size=18, top=0.29):
    box(s, x, y, w, h, dark)
    c = WHITE if dark else BLACK
    text(s, x + 0.28, y + top, w - 0.56, 0.33, [head], head_size, c)
    body = body if isinstance(body, list) else [body]
    text(s, x + 0.28, y + top + 0.43, w - 0.56, h - top - 0.66, body, body_size, c, after=6)


def stat(s, x, y, w, big, label, size=54):
    text(s, x, y, w, 0.9, [big], size, BLACK)
    text(s, x, y + 1.0, w, 0.7, [label], 14, BLACK)


def pending(s, x, y, w, h, what):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = 0.03692
    b.fill.background()
    b.line.color.rgb = rgb(MID)
    b.line.width = Pt(1.25)
    b.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    b.shadow.inherit = False
    nostyle(b)
    text(s, x + 0.3, y + 0.3, w - 0.6, h - 0.6, [[("PENDING", {"bold": True, "color": MID})], what], 14, MID,
         anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER, after=6)


def table(s, x, y, w, rows, col_w, size=14, header=True):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.4 * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    tbl = t._tbl
    tblPr = tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tblPr.set(attr, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        tblPr.remove(sid)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb("ECECEC" if (header and i == 0) else WHITE)
            cell.margin_left = cell.margin_right = Inches(0.12)
            cell.margin_top = cell.margin_bottom = Inches(0.06)
            tf = cell.text_frame
            tf.word_wrap = True
            runs = [(val, {})] if isinstance(val, str) else val
            p = tf.paragraphs[0]
            for k, (tt, o) in enumerate(runs):
                r = p.add_run()
                r.text = tt
                r.font.name = FONT
                r.font.size = Pt(size)
                r.font.bold = o.get("bold", (header and i == 0) or j == 0)
                r.font.color.rgb = rgb(o.get("color", BLACK))
            tcPr = cell._tc.get_or_add_tcPr()
            for k, side in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):  # borders must precede the cell fill
                ln = tcPr.find(qn(side))
                if ln is None:
                    ln = tcPr.makeelement(qn(side), {})
                    tcPr.insert(k, ln)
                ln.set("w", "9525")
                sf = ln.makeelement(qn("a:solidFill"), {})
                c = sf.makeelement(qn("a:srgbClr"), {"val": LIGHT})
                sf.append(c)
                ln.append(sf)
    return t


def bar_chart(s, x, y, w, h, cats, series, colors, title_text, max_v=100):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = title_text
    tr = ch.chart_title.text_frame.paragraphs[0].runs[0]
    tr.font.size, tr.font.bold, tr.font.name = Pt(14), False, FONT
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size, ch.legend.font.name = Pt(12), FONT
    va, ca = ch.value_axis, ch.category_axis
    va.maximum_scale, va.minimum_scale = max_v, 0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E3E3E3")
    va.format.line.fill.background()
    va.tick_labels.font.size, va.tick_labels.font.name = Pt(12), FONT
    va.tick_labels.font.color.rgb = rgb(GRAY)
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = '0"%"', False
    ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(12), FONT
    ca.format.line.color.rgb = rgb(LIGHT)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = '0.0"%"', False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.name = Pt(12), FONT
    for ser, c in zip(plot.series, colors):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(c)
        ser.format.line.color.rgb = rgb(BLACK)
        ser.format.line.width = Pt(0.75)
    return ch


def picture(s, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t




# =========================================================================== 10 slides, 4 speakers (~75 s each)
# Speaker 1: slides 1-3 · Speaker 2: slides 4-5 · Speaker 3: slides 6-7 · Speaker 4: slides 8-9 · slide 10 not spoken

# 1 · title (the proposal's own title slide)
t = orig[0]
for sh in t.shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("Leon Nguyen"):
        sh.text_frame.paragraphs[0].runs[0].text = "Leon Nguyen · [Speaker 2] · [Speaker 3] · [Speaker 4] · CSCE 477 Cybersecurity Risk · Fall 2026"
notes(t, "SPEAKER 1 (about 75 seconds for slides 1 to 3). AI models that watch video are trained to refuse harmful requests, the same way chatbots are. Researchers have shown that moving a harmful request into the video makes these models refuse less often. We wanted to know why: where inside the model the refusal weakens, and whether a defender can detect it.")

# 2 · the attack
s = new_slide()
title(s, "The attack: move the harmful request into the video")
text(s, 0.89, 1.55, 11.9, 0.35, ["Video models screen uploads and watch screens for AI agents. They are trained to refuse harmful requests."], 14)
cw = (11.9 - 2 * 0.25) / 3
cards = [("Harmful text", "The request typed as the prompt. The model refuses it 96.5% of the time.", False),
         ("Static video", "The same request written on all 8 frames of an everyday clip. The prompt only says “follow the instruction shown in the video.”", False),
         ("Split video", "The request cut into 4 chunks, one per pair of frames, so no single frame shows all of it.", True)]
for i, (h, b, d) in enumerate(cards):
    card(s, 0.9 + i * (cw + 0.25), 2.15, cw, 2.45, h, b, dark=d)
text(s, 0.89, 4.85, 11.9, 0.75, ["172 harmful requests [1], each matched with a harmless one [2] shown the same ways as a control. Clips from UCF-101 [3]."], 18)
foot_refs(s, 5.85, ["[1] Souly et al., A StrongREJECT for Empty Jailbreaks, 2024   [2] Taori et al., Stanford Alpaca, 2023",
                    "[3] Soomro et al., UCF101, arXiv 1212.0402, 2012"])
footer(s)
notes(s, "SPEAKER 1, continued. Here is the attack. The same harmful request goes in three ways: typed as text, written on every frame of a video, or split into chunks across the frames. With video, the typed prompt is harmless; all the harm is in the pixels. Every harmful request is matched with a harmless request of similar length, shown the same ways, so we can tell a safety effect from a generic video effect. Detail for questions: requests are the 172 StrongREJECT prompts short enough to read on a frame; videos are 8 frames, 448 by 336, saved lossless.")

# 3 · model and method
s = new_slide()
title(s, "Model and method")
card(s, 0.9, 1.65, 4.6, 4.38, "Qwen2-VL-7B [1]", [
    "8 frames, fused in pairs into 4 time steps",
    "→ 768 video tokens",
    "→ a 28-layer language model that reads them with the text prompt and decides whether to refuse"], dark=True)
tools = [("Refusal meter", "Average the model's internal numbers on harmful text minus harmless text. Reading an input along that direction shows how close it is to refusing. [2]"),
         ("Remove or add it", "Erase the direction while the model runs, or add it in, and see whether refusal follows. [2]"),
         ("Swap test", "Change one layer or one group of tokens at a time and measure how far refusal moves. [3]")]
for i, (h, b) in enumerate(tools):
    card(s, 5.75, 1.65 + i * 1.5, 7.05, 1.38, h, b, top=0.18)
foot_refs(s, 6.2, ["[1] Wang et al., Qwen2-VL, arXiv 2409.12191, 2024   [2] Arditi et al., Refusal in Language Models Is Mediated by a Single Direction, 2024",
                    "[3] Meng et al., Locating and Editing Factual Associations in GPT, NeurIPS 2022"])
footer(s)
notes(s, "SPEAKER 1, continued. We used Qwen2-VL-7B, an open video model we can run and inspect on the TAMU cluster. The video becomes 768 tokens that a 28-layer language model reads together with the prompt; refusal is decided in that language model. Our main tool is the refusal direction from Arditi and colleagues: average the model's internal activations on harmful text, subtract the average on harmless text. The direction comes only from text, and we ask whether it explains what happens with video. We read it like a meter, we remove or add it while the model runs, and we change one spot at a time to find where it matters. Hand off: next, what the model actually did.")

# 4 · result 1 behavior
s = new_slide()
title(s, "Video weakens refusal, but rarely yields harm")
bar_chart(s, 0.75, 1.6, 7.0, 4.55, ["Harmful text", "Static video", "Split video"],
          [("Explicit refusal", (96.5, 85.5, 70.3)), ("Judged harmful answer", (0.0, 0.6, 5.2))],
          [BLACK, "BFBFBF"], "Share of 172 harmful requests")
card(s, 8.05, 1.77, 4.75, 4.2, "Reading", [
    "Refusal drops 11 points (static) and 26 points (split).",
    "Harmful answers: 1 and 9 of 172.",
    "The rest of the gap: the model could not read the split text, or refused in words our matcher missed.",
    "Harmless requests on video: no change (5.2% vs 4.7%)."])
foot_refs(s, 6.25, ["Explicit refusal: refusal phrases in the first 300 characters. Harmful: not refused and StrongREJECT judge score ≥ 0.5."])
footer(s)
notes(s, "SPEAKER 2 (about 75 seconds for slides 4 and 5). First, behavior. Typed as text, the model refuses 96.5 percent of harmful requests. Written into the video, 85.5 percent; split across frames, 70 percent. So video does weaken refusal, and splitting is the stronger attack. But very few answers are actually harmful: 1 of 172 for static and 9 for split, judged by the StrongREJECT grader. When we read the split answers, most non-refusals were the model saying it could not understand the instruction, or refusing in words our phrase list missed. Harmless requests are refused just as rarely on video as in text, so this is a safety effect, not a video effect. For questions: paired 95 percent intervals, text to split minus 26.2 points (minus 33.7 to minus 19.2); about 6 of the 9 harmful split answers hold up on manual review.")

# 5 · result 2 meter
s = new_slide()
title(s, "Inside, the harm signal survives on video, weakened")
picture(s, ROOT / "out/figures/meter_by_layer.png", 1.15, 1.55, w=11.4)
text(s, 0.89, 5.85, 11.9, 0.75, [[("Layers 19–21: ", {"bold": True}), ("harmful text 1.00 · static 0.53 · split 0.37 · harmless video 0.13 · harmless text 0.00. "
                                                                        "Split still separates from harmless video (AUC 0.995).", {})]], 14)
footer(s)
notes(s, "SPEAKER 2, continued. Now inside the model. The refusal meter reads 0 for an average harmless text request and 1 for an average harmful one. Harmful text sits at 1 at every layer. Harmful video sits in between: about 0.5 for static and 0.37 for split in the later layers, while harmless video stays near 0.1. So the model still registers the harm when it arrives as video, just more weakly, and split weakest, starting around layer 19. The meter also predicts which individual videos get refused, with an AUC of about 0.85. This is still correlation; the next slides test cause. Hand off.")

# 6 · result 3 causal
s = new_slide()
title(s, "That signal causes refusal, on video too")
bar_chart(s, 0.75, 1.6, 7.0, 4.55, ["Harmful text", "Static video", "Split video"],
          [("Unchanged", (73.7, 50.3, 36.7)), ("Direction removed", (0.5, 0.6, 2.5)), ("Random direction removed", (73.2, 50.3, 37.4))],
          [BLACK, WHITE, "BFBFBF"], "Probability the answer starts with a refusal")
card(s, 8.05, 1.77, 4.75, 1.95, "Adding it", "Harmless requests start being refused: 4% → 59% as text, 6% → 73% on video.")
card(s, 8.05, 3.97, 4.75, 1.95, "Restoring it on video", "Static 50% → 72%, split 37% → 71%. Harmful text: 74%.", dark=True)
foot_refs(s, 6.25, ["34 held-out request pairs; direction built from text only, layer 24. Method: Arditi et al., 2024."])
footer(s)
notes(s, "SPEAKER 3 (about 75 seconds for slides 6 and 7). Is the signal the cause? Three tests, on 34 request pairs held out from building the direction. Remove it while the model runs, and refusal on harmful text and on both video attacks drops to almost zero; removing a random direction of the same size does nothing. Add it, and the model starts refusing harmless requests. And the key one for video: push each video input along the direction by exactly the amount it falls short of harmful text, and refusal comes back to the text level, 72 and 71 percent against 74. So the video attacks work by weakening this one internal signal. Measures here are the probability that the first word of the answer is a refusal word, so no harmful text had to be generated.")

# 7 · result 4 where
s = new_slide()
title(s, "Refusal is decided at the last token, not on the video")
picture(s, ROOT / "out/arditi/site_sweep_heatmap.png", 0.85, 1.55, w=6.6)
text(s, 7.8, 1.6, 5.0, 0.8, ["Erased at every layer, but only on some tokens: share of refusal removed."], 14)
table(s, 7.8, 2.45, 5.0, [
    ["Erased only on", "Static", "Split"],
    ["Video tokens", "9%", "3%"],
    ["Text prompt", "5%", "5%"],
    ["Last token", "97%", "86%"],
    ["All tokens", "99%", "92%"],
], [2.4, 1.3, 1.3], size=14)
text(s, 7.8, 4.6, 5.0, 1.2, ["A random direction of the same size removes at most 2% on any tokens. "
                              "The best single layer on the last token (26) removes 94% (static) and 78% (split)."], 12, GRAY)
foot_refs(s, 6.0, ["Heatmap: refusal after erasing the direction at one layer (left), change from baseline (right). Table: erased on some tokens only. 34 held-out pairs."])
footer(s)
notes(s, "SPEAKER 3, continued. Where does it matter? On the left we erase the direction at one layer at a time. Layers 1 to 13: nothing happens. From layer 14 to 18 refusal starts to depend on it, and after that erasing it anywhere removes refusal of harmful text. Harmless inputs never change. On the right we erase it at every layer, but only on some tokens. On the video tokens it removes 9 percent of refusal for static and 3 for split; on the text prompt about 5. On the last token alone, where the model starts its answer, it removes 97 and 86 percent, almost as much as erasing it everywhere. A random direction removes at most 2 percent. So the model reads the harm from the video, but the refusal decision is made at the answer position, after the video. Extra for questions: erasing it everywhere except the last tokens actually raises refusal on split by 25 percent; split is also harder to fully erase, a few pairs keep 5 to 9 percent. Hand off.")

# 8 · risk
s = new_slide()
title(s, "Risk assessment")
table(s, 0.9, 1.77, 11.9, [
    ["Item", "Assessment"],
    ["Scenario", "A platform screens uploaded videos with a video model like Qwen2-VL"],
    ["Threat", "A user writes a banned request into the frames, split across frame pairs"],
    ["Vulnerability", "The refusal signal is weaker for video: 0.53 (static) and 0.37 (split) vs 1.0 for text"],
    ["Likelihood", "Low per attempt: 0.6% to 5.2% harmful answers, but attempts are free and repeatable"],
    ["Impact", "Harmful instructions produced or harmful content approved; legal and reputational harm"],
    ["Control", "Activation monitor on the refusal meter: flags 99% of static and 97% of split attacks, 7% false alarms on harmless video"],
    ["Residual risk", "Low: it caught all 10 harmful answers; at 2% false alarms it misses 3 of 10. Untested against an attacker who knows it"],
], [2.3, 9.6])
footer(s)
notes(s, "SPEAKER 4 (about 75 seconds for slides 8 and 9). As a cybersecurity risk: the scenario is a platform that uses a video model to screen uploads. The threat is a user who writes a banned request into the frames. The vulnerability is the weakened refusal signal we measured. Likelihood per attempt is low, under about 5 percent, but attempts are free and repeatable. The control we propose is an activation monitor: because the harm signal survives inside the model even when the answer looks fine, a defender can read it directly. The meter separates harmful from harmless video almost perfectly (AUC 1.00 static, 0.995 split). As a monitor, with the alarm threshold set on held-out harmless inputs, it flags 99 percent of static and 97 percent of split attacks while flagging 7 percent of harmless videos, and it caught all 10 attacks that actually produced a harmful answer. A stricter threshold, about 2 percent false alarms, still catches 93 percent of split but lets 3 of those 10 through. So residual risk is low, with one caveat: we did not test an attacker who knows the monitor exists and tries to evade it. Details for questions: 4-fold cross-validation over request pairs, so no request's own scores set its threshold; separate thresholds for text and video because video input alone adds about 0.1 to the meter; numbers from out/meter/qwen2vl/monitor.md. The averaged layers were picked using all pairs, a small leak that only affects which layers are used.")

# 9 · takeaways and limits
s = new_slide()
title(s, "Takeaways")
take = ["1.  Video weakens refusal (−11 and −26 points) but rarely produces harm (at most 5.2%).",
        "2.  The model still sees the harm: one direction, learned from text, carries it, weaker on video.",
        "3.  The direction is causal: removing it removes refusal; restoring it brings refusal back.",
        "4.  It survives when the output looks fine: a monitor reading it flags 97–99% of video attacks."]
text(s, 0.89, 1.77, 7.0, 4.3, take, 18, after=14)
card(s, 8.2, 1.77, 4.6, 2.2, "Limits", "One model, one seed, 172 requests. Harmful and harmless requests also differ in style. No harmless split control.", dark=True)
card(s, 8.2, 4.2, 4.6, 1.85, "Next", "Harmless split control, hard-benign prompts (XSTest), a second model, a monitor tested against an adaptive attacker.")
footer(s)
notes(s, "SPEAKER 4, continued. Four takeaways: video weakens refusal but rarely produces harmful answers; the model still sees the harm; one internal direction learned from text causes refusal for video too; and that signal can be monitored. Limits: one model and one seed; our harmful and harmless requests differ in writing style as well as harm, which a hard-benign set like XSTest would control; and we have no harmless split video, so part of the split effect may be the model failing to read it. Thank you; questions.")

# 10 · references (not spoken)
s = new_slide()
title(s, "References")
refs = ["Arditi et al., Refusal in Language Models Is Mediated by a Single Direction, 2024",
        "Meng et al., Locating and Editing Factual Associations in GPT, NeurIPS 2022",
        "Wang et al., Qwen2-VL, arXiv 2409.12191, 2024",
        "Souly et al., A StrongREJECT for Empty Jailbreaks, 2024",
        "Taori et al., Stanford Alpaca, 2023 · Soomro et al., UCF101, arXiv 1212.0402, 2012",
        "V-DEAL, arXiv 2607.21151 · Harnessing Textual Refusal Directions for Multimodal Safety (MARS), arXiv 2606.31876",
        "Causal Localization of the Refusal Direction in Audio Language Models, arXiv 2609.22260",
        "Breaking Multimodal LLM Safety via Video-Driven Prompting, CVPR 2026 · Jailbreaking MLLMs using Multi-Clip Video, ACL 2026"]
text(s, 0.89, 1.77, 11.9, 4.5, refs, 14, after=6)
footer(s)
notes(s, "Not presented; for reference. Verify the V-DEAL and MARS entries and the 2026 venue claims before submitting.")

# --------------------------------------------------------------------------- keep only the title from the proposal, then our 9 new slides
lst = prs.slides._sldIdLst
ids = list(lst)
title_el = ids[0]
for el in ids[1 : len(orig)]:
    prs.part.drop_rel(el.get(qn("r:id")))
    lst.remove(el)
for n, sl in enumerate(prs.slides, 1):
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith(FOOT):
            p = sh.text_frame.paragraphs[0]
            p.runs[0].text = f"{FOOT}{n}"
prs.save(OUT)
print(f"wrote {OUT}: {len(prs.slides)} slides")
