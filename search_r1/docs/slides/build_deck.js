// Builds "Learning to Train an Agent" (16 slides) as a .pptx you can import into Google Slides.
//
//   NODE_PATH=/tmp/deckbuild/node_modules node build_deck.js
//
// Colour code (one colour, one role, on every slide):
//   orange = the model (policy)      teal   = environment / scorer
//   yellow = decision / answer       blue   = state (trajectory)
//   grey   = input / context         green  = principles
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = "/Users/rajatpatel/.claude/skills/synced/73f7bc93-8a27-4fa4-b018-fbfbee00ac9f_e2bc3e2c-8048-4311-beef-add215ab0b79/pptx";
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));

const THEME = {
  name: "Learning to Train an Agent",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "1F1F1F", lt1: "FFFFFF", dk2: "274E13", lt2: "EEEEEE",
    accent1: "F6B26B", // orange: model
    accent2: "FFF2CC", // yellow: decision / answer
    accent3: "C9DAF8", // blue: state
    accent4: "A2C4C9", // teal: environment / scorer
    accent5: "D9D2E9", // purple: spare
    accent6: "6AA84F", // green: positive
    hlink: "1155CC", folHlink: "674EA7",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Learning to Train an Agent";
pres.author = "Rajat Patel";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const ORANGE = C.accent1, YELLOW = C.accent2, BLUE = C.accent3, TEAL = C.accent4;
const GREY = C.background2, GREEN = C.text2, WHITE = C.background1;
const MUTED = "595959", LINE = "7F7F7F";

// ---- layouts -------------------------------------------------------------
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.8, fontSize: 32, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: "7F7F7F", align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: "274E13" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.0, w: 8.6, h: 1.0, fontSize: 44, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 2.05, w: 8.6, h: 0.9, fontSize: 20, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});

// ---- helpers -------------------------------------------------------------
function box(slide, name, x, y, w, h, text, fill, o = {}) {
  slide.addText(text, {
    shape: pres.ShapeType.roundRect, rectRadius: o.radius ?? 0.1,
    x, y, w, h, fill: { color: fill },
    line: { color: o.line || LINE, width: o.lw || 1, dashType: o.dash || "solid" },
    color: o.color || C.text1, fontSize: o.size || 14, bold: !!o.bold,
    align: o.align || "center", valign: "middle", margin: o.margin ?? 6,
    objectName: name, isTextBox: true,
  });
}
function label(slide, name, x, y, w, h, text, o = {}) {
  slide.addText(text, {
    x, y, w, h, fontSize: o.size || 14, color: o.color || C.text1, bold: !!o.bold, italic: !!o.italic,
    align: o.align || "left", valign: o.valign || "middle", margin: 0, objectName: name, isTextBox: true,
  });
}
function arrow(slide, name, x1, y1, x2, y2, o = {}) {
  slide.addShape(pres.ShapeType.line, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1,
    line: { color: o.color || MUTED, width: 1.5, dashType: o.dash || "solid", endArrowType: o.noHead ? undefined : "triangle" },
    objectName: name,
  });
}
function source(slide, text) {
  label(slide, "source", 0.5, 5.2, 7.5, 0.3, text, { size: 10, color: "7F7F7F" });
}
function contentSlide(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}

const SLIDES = {};

pres.addSection({ title: "Setup" });
pres.addSection({ title: "Mechanics" });
pres.addSection({ title: "Experiment" });
pres.addSection({ title: "Wrap-up" });

// ---- 1. Title ------------------------------------------------------------
SLIDES.n1 = () => {
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Setup" });
  s.addText("Learning to Train an Agent", { placeholder: "title" });
  s.addText("What I learned building a search agent with reinforcement learning", { placeholder: "body" });
  label(s, "author", 0.7, 3.0, 6, 0.4, "Rajat Patel", { size: 16, color: C.accent3 });
  const items = [["Question", GREY], ["Model", ORANGE], ["Search", TEAL], ["Answer", YELLOW]];
  items.forEach(([t, f], i) => {
    const x = 0.7 + i * 2.15;
    box(s, `chip-${t}`, x, 4.1, 1.7, 0.6, t, f, { size: 14, bold: true, line: "FFFFFF" });
    if (i < items.length - 1) arrow(s, `chip-arrow-${i}`, x + 1.7, 4.4, x + 2.15, 4.4, { color: "FFFFFF" });
  });
  s.addNotes("I wanted to understand how you actually train an agent, so I built the smallest one I could: a model that searches two documents to answer a question, then trained it with reinforcement learning. This talk is what I learned, in the order I learned it. The papers are sources, not the story.");
};

// ---- 2. The question -----------------------------------------------------
SLIDES.n2 = () => {
  const s = contentSlide("The Question", "Setup");
  label(s, "question", 0.5, 1.3, 9, 0.9, "What does it take to train an agent, not just prompt one?", { size: 24, bold: true });
  const cards = [
    ["1", "An environment", "The agent acts. The world answers."],
    ["2", "A reward", "One number that says how it did."],
    ["3", "An update", "Move the model toward what worked."],
  ];
  cards.forEach(([n, head, body], i) => {
    const x = 0.5 + i * 3.1;
    box(s, `card-${n}`, x, 2.5, 2.8, 2.0, "", GREEN, { line: "274E13", radius: 0.12 });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.25, y: 2.75, w: 0.5, h: 0.5, fill: { color: ORANGE }, line: { color: ORANGE, width: 0.5 }, objectName: `num-${n}` });
    label(s, `num-text-${n}`, x + 0.25, 2.75, 0.5, 0.5, n, { size: 16, bold: true, align: "center" });
    label(s, `head-${n}`, x + 0.25, 3.4, 2.4, 0.4, head, { size: 18, bold: true, color: WHITE });
    label(s, `body-${n}`, x + 0.25, 3.8, 2.4, 0.55, body, { size: 14, color: WHITE, valign: "top" });
  });
  s.addNotes("Prompting changes what you ask. Training changes the model. For that you need three things: somewhere for the agent to act, a number that scores what it did, and a way to nudge the model toward higher scores. Everything else in this talk is a detail of one of those three.");
};

// ---- 3. The smallest agent -----------------------------------------------
SLIDES.n3 = () => {
  const s = contentSlide("The Smallest Agent", "Setup");
  box(s, "question", 0.5, 1.5, 1.8, 0.8, "Question", GREY, { bold: true });
  box(s, "model", 3.5, 1.5, 2.0, 0.8, "Model\n(policy)", ORANGE, { bold: true });
  box(s, "search", 7.0, 1.5, 2.5, 0.8, "Search engine\n2 documents", TEAL, { bold: true });
  box(s, "answer", 3.5, 3.2, 2.0, 0.8, "Answer", YELLOW, { bold: true });
  box(s, "grader", 7.0, 3.2, 2.5, 0.8, "Grader\nreward 1 or 0", TEAL, { bold: true });
  box(s, "trajectory", 0.5, 3.2, 2.3, 0.8, "Trajectory\nevery span recorded", BLUE, { bold: true });
  arrow(s, "a-q-m", 2.3, 1.9, 3.5, 1.9);
  arrow(s, "a-m-s", 5.5, 1.72, 7.0, 1.72);
  arrow(s, "a-s-m", 7.0, 2.08, 5.5, 2.08);
  arrow(s, "a-m-a", 4.5, 2.3, 4.5, 3.2);
  arrow(s, "a-a-g", 5.5, 3.6, 7.0, 3.6);
  arrow(s, "a-t-m", 2.4, 3.2, 3.6, 2.3, { dash: "dash", noHead: true });
  label(s, "l-search", 5.5, 1.38, 1.5, 0.3, "<search>", { size: 12, align: "center", color: MUTED });
  label(s, "l-info", 5.5, 2.12, 1.5, 0.3, "<information>", { size: 12, align: "center", color: MUTED });
  label(s, "l-sure", 4.6, 2.6, 1.4, 0.3, "when sure", { size: 12, color: MUTED });
  label(s, "example", 0.5, 4.4, 9, 0.7, "Example: \"What city is the inventor of the Luma compass from?\"  Search the compass, learn Mira Vale, search her name, answer Orin.", { size: 14, color: MUTED, valign: "top" });
  s.addNotes("This is the whole system. A question goes to the model. The model either writes a search or an answer. A search goes to a tiny search engine over two documents and the result comes back as an information block. An answer goes to a grader that returns 1 or 0. The trajectory is the record of everything that happened, and it is what we train on. The example needs two hops: the first document names the inventor, the second gives her city.");
};

// ---- 4. An agent is a loop -----------------------------------------------
SLIDES.n4 = () => {
  const s = contentSlide("An Agent Is a Loop", "Mechanics");
  const rows = [
    ["Prompt", GREY, "Answer the question. What city is the Luma compass inventor from?"],
    ["Model", ORANGE, "<think> I need the inventor. </think> <search>Luma compass</search>"],
    ["Engine", TEAL, "<information> Mira Vale invented the Luma compass. </information>"],
    ["Model", ORANGE, "<think> Now her city. </think> <search>Mira Vale</search>"],
    ["Engine", TEAL, "<information> Mira Vale is from the city of Orin. </information>"],
    ["Model", ORANGE, "<think> Orin. </think> <answer>Orin</answer>"],
  ];
  rows.forEach(([who, fill, text], i) => {
    const y = 1.3 + i * 0.6;
    box(s, `span-${i + 1}`, 0.5, y, 6.4, 0.5, text, fill, { size: 12, align: "left", margin: 8 });
  });
  label(s, "legend-head", 7.3, 1.3, 2.2, 0.4, "Who wrote it?", { size: 18, bold: true });
  [["Prompt", GREY], ["Model", ORANGE], ["Search engine", TEAL]].forEach(([t, f], i) => {
    box(s, `legend-${i}`, 7.3, 1.85 + i * 0.6, 2.2, 0.45, t, f, { size: 14, bold: true });
  });
  label(s, "takeaway", 7.3, 3.75, 2.2, 1.2, "Scoring and training both read only the orange rows.", { size: 14, color: MUTED, valign: "top" });
  s.addNotes("A trajectory is a list of spans, and every span has an author. The prompt is written by me, the search results by the engine, and only the orange spans by the model. That labelling looks bureaucratic, but everything later depends on it: the reward reads the model's final answer, and the training loss touches only the model's tokens.");
};

// ---- 5. Turns are not documents ------------------------------------------
SLIDES.n5 = () => {
  const s = contentSlide("1. Turns Are Not Documents", "Mechanics");
  const turns = [["Turn 1", "<search>"], ["Turn 2", "<search>"], ["Turn 3", "<answer>"]];
  turns.forEach(([t, a], i) => {
    const x = 0.5 + i * 3.3;
    box(s, `turn-${i + 1}`, x, 1.4, 2.4, 0.8, `${t}\n${a}`, i === 2 ? YELLOW : ORANGE, { bold: true });
    if (i < 2) {
      arrow(s, `turn-arrow-${i}`, x + 2.4, 1.8, x + 3.3, 1.8);
      box(s, `reply-${i}`, x + 2.5, 2.0, 0.7, 0.5, "reply", TEAL, { size: 12 });
    }
  });
  box(s, "card-max", 0.5, 2.85, 4.4, 1.35, "", GREY, { line: "BFBFBF" });
  label(s, "card-max-h", 0.7, 2.95, 4.0, 0.4, "max_actions = 3", { size: 18, bold: true });
  label(s, "card-max-b", 0.7, 3.4, 4.0, 0.7, "Model turns. A search or an answer each uses one.", { size: 14, valign: "top" });
  box(s, "card-k", 5.1, 2.85, 4.4, 1.35, "", GREY, { line: "BFBFBF" });
  label(s, "card-k-h", 5.3, 2.95, 4.0, 0.4, "top_k = 1", { size: 18, bold: true });
  label(s, "card-k-b", 5.3, 3.4, 4.0, 0.7, "Documents returned per search. The reply costs no turn.", { size: 14, valign: "top" });
  label(s, "takeaway", 0.5, 4.45, 9, 0.6, "Three turns allow at most two searches, then the answer. I had multiplied two unrelated settings and guessed six.", { size: 14, color: MUTED, valign: "top" });
  s.addNotes("I got this wrong first. I thought three actions times two search results meant six searches. They are unrelated knobs. max_actions counts turns the model takes. top_k says how many documents one search returns, and the reply is not a turn. So with three turns the model can search at most twice and still have a turn left to answer. That budget matters later, because the model learned to spend it badly.");
};

// ---- 6. The scorer shapes behaviour --------------------------------------
SLIDES.n6 = () => {
  const s = contentSlide("2. The Scorer Is Literal", "Mechanics");
  const hdr = (t, al) => ({ text: t, options: { bold: true, align: al || "left", color: MUTED } });
  const cell = (t, o = {}) => ({ text: t, options: o });
  const hl = { fill: { color: YELLOW } };
  const rows = [
    [hdr("The model writes"), hdr("Compared as"), hdr("Reward", "right")],
    [cell("<answer>Orin</answer>"), cell("orin"), cell("1", { align: "right", bold: true })],
    [cell("<answer>  orin </answer>"), cell("orin"), cell("1", { align: "right", bold: true })],
    [cell("<answer>Orin.</answer>", hl), cell("orin.", hl), cell("0", { align: "right", bold: true, ...hl })],
    [cell("<answer>Pelor.</answer><answer>Pelor</answer>"), cell("pelor (last answer wins)"), cell("1", { align: "right", bold: true })],
  ];
  s.addTable(rows, {
    x: 0.5, y: 1.4, w: 9, colW: [5.0, 2.9, 1.1], rowH: 0.5, fontSize: 14, color: "1F1F1F",
    valign: "middle", margin: [0, 0.1, 0, 0.1],
    border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: "D9D9D9" }, { type: "none" }],
    objectName: "scorer-table",
  });
  box(s, "callout", 0.5, 4.2, 9, 0.85, "The scorer lowercases and collapses spaces. It does not strip punctuation, so a trailing full stop earns nothing.", GREY, { line: "BFBFBF", size: 16, align: "left", margin: 12 });
  s.addNotes("The reward is only as smart as the scorer. Mine normalises case and whitespace but not punctuation. I checked by running the scorer, not from a training run: Orin with a full stop scores zero. I predicted it would score one, and I was wrong. Nothing in the model is wrong there; the scorer just defines what counts as right, and training will push the model toward whatever the scorer pays for. The last row is real: in one training run the model wrote two answers and only the last one was graded.");
};

// ---- 7. Train only what the model wrote ----------------------------------
SLIDES.n7 = () => {
  const s = contentSlide("3. Train Only What the Model Wrote", "Mechanics");
  const toks = [
    ["</", 0.55, ORANGE], ["search", 0.85, ORANGE], [">", 0.45, ORANGE],
    ["<information>", 1.55, TEAL], ["Mira", 0.75, TEAL], ["Vale", 0.75, TEAL], ["</information>", 1.65, TEAL],
    ["<think>", 1.05, ORANGE], ["Orin", 0.75, ORANGE],
  ];
  let x = 0.5;
  toks.forEach(([t, w, f], i) => {
    box(s, `tok-${i}`, x, 1.4, w, 0.6, t, f, { size: 12, margin: 2, radius: 0.06 });
    label(s, `tok-flag-${i}`, x, 2.05, w, 0.3, f === ORANGE ? "train" : "context", { size: 12, align: "center", color: f === ORANGE ? "274E13" : MUTED, bold: f === ORANGE });
    x += w + 0.05;
  });
  label(s, "legend", 0.5, 2.6, 9, 0.4, "Orange: written by the model, in the loss.  Teal: written by the search engine, read but never trained on.", { size: 14, color: MUTED });
  box(s, "card-rule", 0.5, 3.2, 4.4, 1.5, "", GREY, { line: "BFBFBF" });
  label(s, "card-rule-h", 0.7, 3.3, 4.0, 0.4, "The rule", { size: 18, bold: true });
  label(s, "card-rule-b", 0.7, 3.75, 4.0, 1.05, "A position trains only if the next token is the model's.", { size: 14, valign: "top" });
  box(s, "card-why", 5.1, 3.2, 4.4, 1.5, "", GREY, { line: "BFBFBF" });
  label(s, "card-why-h", 5.3, 3.3, 4.0, 0.4, "Why", { size: 18, bold: true });
  label(s, "card-why-b", 5.3, 3.75, 4.0, 1.05, "Train on search results and the model learns to invent them. One attempt in my runs typed its own <information> block.", { size: 14, valign: "top" });
  source(s, "Source: Search-R1 (arXiv 2503.09516)");
  s.addNotes("The model reads the whole trajectory but should only learn from what it wrote. A language model at position i predicts token i+1, so a position is trained only when the next token is the model's. The search results are the environment's words. If we trained on them, the model would learn to hallucinate search results, and in one rollout it did exactly that: it typed an information block itself. This is the loss masking idea from Search-R1.");
};

// ---- 8. One reward, many tokens ------------------------------------------
SLIDES.n8 = () => {
  const s = contentSlide("One Reward, Many Tokens", "Mechanics");
  label(s, "h-attempt", 0.5, 1.3, 1.2, 0.3, "Attempt", { size: 12, color: MUTED });
  label(s, "h-reward", 1.6, 1.3, 0.9, 0.3, "Reward", { size: 12, color: MUTED });
  label(s, "h-adv", 2.9, 1.3, 2.7, 0.3, "Advantage", { size: 12, color: MUTED });
  const rewards = [1, 0, 0, 0];
  const adv = [1.73, -0.58, -0.58, -0.58];
  const zero = 3.6, scale = 0.6;
  s.addShape(pres.ShapeType.line, { x: zero, y: 1.65, w: 0, h: 2.35, line: { color: LINE, width: 1 }, objectName: "zero-line" });
  rewards.forEach((r, i) => {
    const y = 1.75 + i * 0.55;
    label(s, `att-${i}`, 0.5, y, 1.1, 0.4, `Attempt ${i + 1}`, { size: 14 });
    label(s, `rew-${i}`, 1.6, y, 0.8, 0.4, r.toFixed(1), { size: 14, bold: true });
    const w = Math.abs(adv[i]) * scale;
    const pos = adv[i] > 0;
    s.addShape(pres.ShapeType.rect, { x: pos ? zero : zero - w, y: y + 0.05, w, h: 0.3, fill: { color: pos ? C.accent6 : "999999" }, line: { color: pos ? C.accent6 : "999999", width: 0.5 }, objectName: `bar-${i}` });
    label(s, `adv-${i}`, pos ? zero + w + 0.08 : zero - w - 0.7, y, 0.62, 0.4, (pos ? "+" : "\u2212") + Math.abs(adv[i]).toFixed(2), { size: 12, align: pos ? "left" : "right" });
  });
  label(s, "formula", 0.5, 4.2, 5.2, 0.8, "Group of four, rewards 1, 0, 0, 0. Advantage is the reward minus the group average, divided by the spread.", { size: 14, color: MUTED, valign: "top" });
  const points = [
    ["One score per attempt.", "Every token the model wrote in that attempt gets the same advantage."],
    ["Search is never graded directly.", "It is reinforced because it sat inside a winning attempt."],
    ["Credit assignment is the weak spot.", "A filler sentence in a winning attempt is pushed as hard as the search that found the answer."],
  ];
  points.forEach(([h, b], i) => {
    const y = 1.3 + i * 1.2;
    label(s, `pt-h-${i}`, 6.1, y, 3.4, 0.3, h, { size: 14, bold: true });
    label(s, `pt-b-${i}`, 6.1, y + 0.32, 3.4, 0.75, b, { size: 14, valign: "top" });
  });
  s.addNotes("This is the part that surprised me. The reward is one number for a whole attempt, but an attempt is hundreds of tokens. So we compare attempts within a group: score each, subtract the group average, divide by the spread. The winner gets a positive advantage, the losers negative, and every token the model wrote inherits its attempt's advantage. Nobody tells the model which search was the good one. It has to work that out from many attempts. And if every attempt in a group scores the same, the advantage is zero and the step teaches nothing.");
};

// ---- 9. Experiment --------------------------------------------------------
SLIDES.n9 = () => {
  const s = contentSlide("5. Does a Format Reward Help?", "Experiment");
  const hdr = (t) => ({ text: t, options: { bold: true, align: "center", color: MUTED } });
  const c = (t, o = {}) => ({ text: t, options: { align: "center", ...o } });
  const hl = { fill: { color: YELLOW } };
  const rows = [
    [hdr("Correct?"), hdr("Format ok?"), hdr("Outcome only"), hdr("With format")],
    [c("yes"), c("yes"), c("1.0", { bold: true }), c("1.0", { bold: true })],
    [c("yes"), c("no"), c("1.0", { bold: true }), c("0.8", { bold: true })],
    [c("no", hl), c("yes", hl), c("0.0", { bold: true, ...hl }), c("0.2", { bold: true, ...hl })],
    [c("no"), c("no"), c("0.0", { bold: true }), c("0.0", { bold: true })],
  ];
  s.addTable(rows, {
    x: 0.5, y: 1.4, w: 5.4, colW: [1.2, 1.4, 1.5, 1.3], rowH: [0.6, 0.5, 0.5, 0.5, 0.5], fontSize: 14, color: "1F1F1F",
    valign: "middle", margin: [0, 0.05, 0, 0.05],
    border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: "D9D9D9" }, { type: "none" }],
    objectName: "reward-table",
  });
  box(s, "stat-acc", 6.3, 1.4, 3.2, 1.2, "", GREY, { line: "BFBFBF" });
  label(s, "stat-acc-n", 6.5, 1.5, 2.8, 0.55, "0.75 \u2192 0.50", { size: 26, bold: true });
  label(s, "stat-acc-l", 6.5, 2.05, 2.8, 0.45, "Held-out accuracy, identical in both runs", { size: 12, color: MUTED, valign: "top" });
  box(s, "stat-upd", 6.3, 2.8, 3.2, 1.2, "", GREY, { line: "BFBFBF" });
  label(s, "stat-upd-n", 6.5, 2.9, 2.8, 0.55, "4 of 6 vs 6 of 6", { size: 26, bold: true });
  label(s, "stat-upd-l", 6.5, 3.45, 2.8, 0.45, "Steps that changed the model, outcome vs format", { size: 12, color: MUTED, valign: "top" });
  label(s, "caveat", 0.5, 4.25, 9, 0.7, "Next version: pay the format bonus only when the answer is right. Four evaluation questions, one seed, a warm-started model: a feasibility check, not evidence.", { size: 14, color: MUTED, valign: "top" });
  source(s, "Source: format reward, Jin et al., Empirical Study on RL for Reasoning-Search Interleaved LLM Agents (arXiv 2505.15117)");
  s.addNotes("Same data, same seed, same steps; the only difference is the reward. The format variant mixes 80 percent correctness with 20 percent format validity. The highlighted row is its weak spot: a wrong answer with valid format still earns 0.2. For future runs I decided to gate the bonus so it only applies when the answer is correct, but this run used the ungated version shown here. Result: accuracy 0.75 to 0.50 in both, which means nothing with only four questions. The one visible difference is that the format reward made all six steps update, where outcome-only skipped two because every attempt in the group scored the same. That is a hint about why shaping rewards can help, not proof.");
};

// ---- 10. What went wrong ---------------------------------------------------
SLIDES.n10 = () => {
  const s = contentSlide("What Went Wrong", "Experiment");
  function card(x, name, head, rows, foot) {
    box(s, `${name}-card`, x, 1.3, 4.4, 3.75, "", GREY, { line: "BFBFBF" });
    label(s, `${name}-head`, x + 0.25, 1.4, 3.9, 0.4, head, { size: 18, bold: true });
    rows.forEach(([t, f, dash], i) => {
      box(s, `${name}-row-${i}`, x + 0.25, 1.95 + i * 0.55, 3.9, 0.45, t, f, { size: 12, align: "left", margin: 8, dash: dash ? "dash" : "solid" });
    });
    label(s, `${name}-foot`, x + 0.25, 4.2, 3.9, 0.7, foot, { size: 14, valign: "top" });
  }
  card(0.5, "budget", "Ran out of turns", [
    ["Turn 2: search Neri Birch", ORANGE],
    ["Reply: Neri Birch is from Cavren", TEAL],
    ["Turn 3: search Cavren (to confirm)", ORANGE],
    ["Out of turns. No answer, reward 0", GREY, true],
  ], "It had the answer and used its last turn to double-check.");
  card(5.1, "fake", "Wrote its own search results", [
    ["Turn 2: search, then typed <information>", ORANGE, true],
    ["Real reply: Una Moss is from Soren", TEAL],
    ["Turn 3: <answer>Soren</answer>, no <think>", ORANGE],
  ], "Right answer, invalid format: 0.8, not 1.0.");
  s.addNotes("Two real failures from the runs. On the left, the model found the right city and then searched again to confirm it, burning the last turn, so no answer and no reward. Over-searching, not bad formatting, was the main failure. On the right, a rollout wrote its own information block after the search, which is exactly what the loss mask is meant to stop it from learning, and it also skipped the think tag in the last turn, so the format reward docked it 0.2.");
};

// ---- 11. What I can't claim -----------------------------------------------
SLIDES.n11 = () => {
  const s = contentSlide("What I Can't Claim", "Wrap-up");
  box(s, "limits-card", 0.5, 1.3, 4.4, 3.5, "", GREY, { line: "BFBFBF" });
  label(s, "limits-head", 0.7, 1.4, 4.0, 0.4, "Not shown by these runs", { size: 18, bold: true });
  s.addText([
    { text: "Four evaluation questions and one seed.", options: { bullet: true, breakLine: true } },
    { text: "A warm-started model that already knew the tags, so there was little format to fix.", options: { bullet: true, breakLine: true } },
    { text: "Any accuracy gain: every run went from 0.75 to 0.50.", options: { bullet: true } },
  ], { x: 0.7, y: 1.9, w: 4.0, h: 2.7, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 8, margin: 0, objectName: "limits-list", isTextBox: true });
  box(s, "next-card", 5.1, 1.3, 4.4, 3.5, "", GREEN, { line: "274E13" });
  label(s, "next-head", 5.3, 1.4, 4.0, 0.4, "What the tests did show", { size: 18, bold: true, color: WHITE });
  s.addText([
    { text: "Redrawing tied groups made 6 of 6 steps update, at 1.8x the rollouts.", options: { bullet: true, breakLine: true } },
    { text: "Dr. GRPO's length fix is real in the loss, but changed nothing here.", options: { bullet: true, breakLine: true } },
    { text: "Still untested: a base model with no warm start.", options: { bullet: true } },
  ], { x: 5.3, y: 1.9, w: 4.0, h: 2.7, fontSize: 14, color: WHITE, valign: "top", paraSpaceAfter: 8, margin: 0, objectName: "next-list", isTextBox: true });
  s.addNotes("Be honest about what this is. Four evaluation questions, one seed, and a model that was already fine-tuned on the protocol. The runs show that the pipeline works end to end and where it fails, not which method is better. What the tests did show is mechanical: redrawing tied groups gave an update on every step for 1.8 times the rollouts, and the Dr. GRPO length fix does what it says in unit tests and a toy, with no effect on accuracy in this setup.");
};

// ---- 12. Checklist ---------------------------------------------------------
SLIDES.n12 = () => {
  const s = contentSlide("A Checklist for Any Agent", "Wrap-up");
  const qs = [
    "Can I say who wrote every token, and train only on the model's?",
    "Is the reward computed from the model's output alone?",
    "What does the scorer reward, and what does it quietly punish?",
    "What happens when the action budget runs out?",
    "Will a group of attempts score differently, or will steps be skipped?",
    "Does my evaluation set share anything with training?",
  ];
  qs.forEach((q, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.5 + col * 4.6, y = 1.3 + row * 1.2;
    box(s, `check-${i + 1}`, x, y, 4.4, 1.0, "", GREEN, { line: "274E13", radius: 0.12 });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.2, y: y + 0.27, w: 0.46, h: 0.46, fill: { color: ORANGE }, line: { color: ORANGE, width: 0.5 }, objectName: `check-num-${i + 1}` });
    label(s, `check-num-t-${i + 1}`, x + 0.2, y + 0.27, 0.46, 0.46, String(i + 1), { size: 16, bold: true, align: "center" });
    label(s, `check-q-${i + 1}`, x + 0.85, y + 0.1, 3.4, 0.8, q, { size: 14, color: WHITE });
  });
  s.addNotes("If I train a different agent tomorrow, these are the questions I ask first. They came from mistakes I made in this project: not knowing who wrote a span, a scorer that punished a full stop, a turn budget that ran out, groups where every attempt scored the same, and an evaluation set that was too small to mean anything.");
};


// ---- 13. Six things I got wrong --------------------------------------------
SLIDES.n13 = () => {
  const s = contentSlide("Six Lessons, Mostly Wrong Predictions", "Setup");
  const hdr = (t) => ({ text: t, options: { bold: true, color: MUTED } });
  const c = (t, o = {}) => ({ text: t, options: o });
  const rows = [
    [hdr("#"), hdr("Where I was wrong or surprised"), hdr("What was true")],
    [c("1", { bold: true }), c("3 turns x 2 documents = 6 searches"), c("Turns and documents are unrelated: 2 searches")],
    [c("2", { bold: true }), c("A right answer is a right answer"), c("The scorer is literal; only the outcome counts")],
    [c("3", { bold: true }), c("Surprised: a rollout typed its own search result"), c("Train only on what the model wrote")],
    [c("4", { bold: true }), c("Surprised: 2 of 6 steps tied and taught nothing"), c("A group that all ties teaches nothing")],
    [c("5", { bold: true }), c("A format bonus will help (no gain in my run)"), c("The real failure was over-searching")],
    [c("6", { bold: true }), c("Dr. GRPO will improve results"), c("It removes a bias; my test showed no gain")],
  ];
  s.addTable(rows, {
    x: 0.5, y: 1.3, w: 9, colW: [0.5, 3.9, 4.6], rowH: [0.45, 0.58, 0.58, 0.58, 0.58, 0.58, 0.58], fontSize: 14, color: "1F1F1F",
    valign: "middle", margin: [0, 0.08, 0, 0.08],
    border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: "D9D9D9" }, { type: "none" }],
    objectName: "six-table",
  });
  s.addNotes("Here is the whole talk on one slide. Each row is something I believed, and what turned out to be true. A common thread runs through all six: the agent does exactly what the score says, so most of the work is finding out what the score really says.");
};

// ---- 14. Only the outcome counts -------------------------------------------
SLIDES.n14 = () => {
  const s = contentSlide("2. Only the Outcome Counts", "Mechanics");
  function card(x, name, head, rows) {
    box(s, `${name}-card`, x, 1.3, 4.4, 3.2, "", GREY, { line: "BFBFBF" });
    label(s, `${name}-head`, x + 0.25, 1.4, 3.9, 0.4, head, { size: 18, bold: true });
    rows.forEach(([t, f, dash], i) => {
      box(s, `${name}-row-${i}`, x + 0.25, 1.95 + i * 0.55, 3.9, 0.45, t, f, { size: 12, align: "left", margin: 8, dash: dash ? "dash" : "solid", bold: i === rows.length - 1 });
    });
  }
  card(0.5, "good", "Wrong final answer (illustration)", [
    ["Searched for the right document", ORANGE],
    ["Reply: Mira Vale is from Orin", TEAL],
    ["Answer: Orin.", ORANGE],
    ["Reward 0", GREY, true],
  ]);
  card(5.1, "lucky", "Lucky guess (illustration)", [
    ["Skipped the search and guessed", ORANGE],
    ["Answer: Orin", ORANGE],
    ["Reward 1", C.accent6],
  ]);
  label(s, "takeaway", 0.5, 4.7, 9, 0.45, "Like paying a sales team only on closed deals: the score cannot tell skill from luck.", { size: 14, color: MUTED });
  s.addNotes("Only the final answer is scored. That is simple and hard to fool, but it has a blind spot. An agent that did all the right work and then wrote a slightly wrong final answer scores zero, while an agent that guessed right scores one. Both cards are illustrations of what the score allows, not cases I observed in a run. The real case from my runs is on the What Went Wrong slide: the agent had the right answer, spent its last turn searching again, and scored zero. It is like paying a sales team only on closed deals: the rep who spent months building trust gets nothing if the client walks, and a client who was always going to buy pays the full bonus. And because the reward arrives only at the end, credit for the search steps comes from the final result, all at once.");
};

// ---- 15. Groups that tie teach nothing -------------------------------------
SLIDES.n15 = () => {
  const s = contentSlide("4. Groups That Tie Teach Nothing", "Mechanics");
  const hdr = (t) => ({ text: t, options: { bold: true, align: "center", color: MUTED } });
  const c = (t, o = {}) => ({ text: t, options: { align: "center", ...o } });
  const hl = { fill: { color: YELLOW } };
  const rows = [
    [hdr("Model is right"), hdr("Group of 4 ties")],
    [c("5% of the time"), c("81%", { bold: true })],
    [c("25% of the time"), c("32%", { bold: true })],
    [c("50% of the time", hl), c("12%", { bold: true, ...hl })],
    [c("95% of the time"), c("81%", { bold: true })],
  ];
  s.addTable(rows, {
    x: 0.5, y: 1.3, w: 4.6, colW: [2.5, 2.1], rowH: [0.55, 0.5, 0.5, 0.5, 0.5], fontSize: 14, color: "1F1F1F",
    valign: "middle", margin: [0, 0.05, 0, 0.05],
    border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: "D9D9D9" }, { type: "none" }],
    objectName: "tie-table",
  });
  box(s, "stat-steps", 5.4, 1.3, 4.1, 1.2, "", GREY, { line: "BFBFBF" });
  label(s, "stat-steps-n", 5.6, 1.4, 3.7, 0.55, "4 of 6 \u2192 6 of 6", { size: 26, bold: true });
  label(s, "stat-steps-l", 5.6, 1.95, 3.7, 0.45, "Steps that updated the model, with a redraw on ties", { size: 12, color: MUTED, valign: "top" });
  box(s, "stat-cost", 5.4, 2.7, 4.1, 1.2, "", GREY, { line: "BFBFBF" });
  label(s, "stat-cost-n", 5.6, 2.8, 3.7, 0.55, "24 \u2192 44 rollouts", { size: 26, bold: true });
  label(s, "stat-cost-l", 5.6, 3.35, 3.7, 0.45, "One hard question needed four draws on its own", { size: 12, color: MUTED, valign: "top" });
  label(s, "takeaway", 0.5, 4.2, 9, 0.8, "If every attempt scores the same, every advantage is zero and nothing is learned. My fix, a simple version of DAPO's dynamic sampling: draw a fresh group for the same question until the scores differ.", { size: 14, color: MUTED, valign: "top" });
  source(s, "Source: dynamic sampling idea from DAPO, Yu et al. (arXiv 2503.14476)");
  s.addNotes("Training compares attempts within a group. If all four attempts score the same, nobody is above or below the group average, every advantage is zero, and the step teaches nothing. Like a manager rating four candidates as meets expectations: the review exists but cannot say who to promote. It happens most on questions that are too easy or too hard: at 50 percent accuracy only 12 percent of groups tie, at 5 or 95 percent, 81 percent do. In my run two of six steps tied in the baseline. Redrawing the group for the same question made all six steps update, at the cost of 44 rollouts instead of 24, and one hard question took four draws by itself. This is not matched on update count, and accuracy was unchanged at 0.50 on four evaluation questions.");
};

// ---- 16. Dr. GRPO ----------------------------------------------------------
SLIDES.n16 = () => {
  const s = contentSlide("6. Dr. GRPO: My Prediction Failed", "Experiment");
  const hdr = (t, al) => ({ text: t, options: { bold: true, align: al || "center", color: MUTED } });
  const c = (t, o = {}) => ({ text: t, options: { align: "center", ...o } });
  const rows = [
    [hdr("Wrong attempt", "left"), hdr("GRPO"), hdr("Dr. GRPO")],
    [c("40 words", { align: "left" }), c("1.0x", { bold: true }), c("1.0x", { bold: true })],
    [c("100 words", { align: "left" }), c("0.4x", { bold: true }), c("1.0x", { bold: true })],
    [c("200 words", { align: "left" }), c("0.2x", { bold: true }), c("1.0x", { bold: true })],
  ];
  s.addTable(rows, {
    x: 0.5, y: 1.3, w: 4.6, colW: [1.9, 1.35, 1.35], rowH: [0.5, 0.45, 0.45, 0.45], fontSize: 14, color: "1F1F1F",
    valign: "middle", margin: [0, 0.05, 0, 0.05],
    border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: "D9D9D9" }, { type: "none" }],
    objectName: "length-table",
  });
  label(s, "table-note", 0.5, 3.25, 4.6, 0.3, "Blame per word, relative to the shortest attempt", { size: 12, color: MUTED });
  box(s, "card-result", 5.4, 1.3, 4.1, 1.75, "", GREY, { line: "BFBFBF" });
  label(s, "card-result-h", 5.6, 1.4, 3.7, 0.35, "Prediction vs result", { size: 18, bold: true });
  label(s, "card-result-b", 5.6, 1.8, 3.7, 1.15, "Expected Dr. GRPO to do better. Accuracy was the same, and with 5 turns GRPO searched less (2.13 vs 2.31).", { size: 14, valign: "top" });
  s.addImage({ path: path.join(__dirname, "..", "..", "experiments", "dr_grpo_toy", "curves.png"), x: 0.5, y: 3.65, w: 5.2, h: 1.52, altText: "Toy search agent training curves: accuracy, ran-out-of-turns rate and searches per rollout for GRPO and Dr. GRPO" });
  label(s, "why", 6.0, 3.7, 3.5, 1.3, "Why: the same rule that spares long wrong answers also gives short right answers more credit per word.", { size: 14, color: MUTED, valign: "top" });
  source(s, "Source: Understanding R1-Zero-Like Training, Dr. GRPO (arXiv 2503.20783). Toy: 30 seeds");
  s.addNotes("I expected Dr. GRPO to improve results. It changes how the score is spread across an attempt: plain GRPO splits it by the attempt's own length, so a 200-word wrong answer gets five times less blame per word than a 40-word one, while Dr. GRPO divides by one fixed number. The paper's claim is about removing that length bias, not raising accuracy. My real run showed no difference. To isolate the effect I built a toy agent with the same loss functions: accuracy was the same, and with five turns plain GRPO searched less than Dr. GRPO, the opposite of what I predicted. The reason is that the length bias has two sides: long wrong answers get less blame per word, but short right answers get more credit per word, which in a capped search agent acts like a free nudge against wasting searches. A fix for a bias only helps where the bias hurts.");
};

const ORDER = [1, 2, 3, 4, 13, 5, 6, 14, 7, 8, 15, 9, 10, 16, 11, 12];
ORDER.forEach((n) => SLIDES[`n${n}`]());

(async () => {
  const out = path.join(__dirname, "learning_to_train_an_agent.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
