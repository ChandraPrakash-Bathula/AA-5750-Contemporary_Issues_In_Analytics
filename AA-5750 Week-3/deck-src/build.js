// Week-3 deck: Convolutional Neural Networks (AA-5750). Run: node build.js
const pptxgen = require("pptxgenjs");
const path = require("path");
const DIMS = require("./dims.json");
const N = require("./numbers.json");
const { applyTheme } = require("/Users/chandraprakashbathula/.claude/skills/synced/a005d831-89b5-451d-a6b5-0cf9d57adf3b_07858a61-026d-4f02-9427-0f99bb99146b/pptx/scripts/apply_theme.js");

const INK = "1B1F24", AMBER = "E09F3E", TEAL = "335C67", RED = "9E2A2B", GREY = "6B7280", LIGHT = "EEF1F4", WHITE = "FFFFFF", MIST = "F6F7F9";
const THEME = {
  name: "AA-5750", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: INK, lt1: WHITE, dk2: TEAL, lt2: LIGHT, accent1: AMBER, accent2: TEAL, accent3: RED, accent4: GREY, accent5: "540B0E", accent6: "9CA3AF", hlink: TEAL, folHlink: RED },
};
const OUT = "/Users/chandraprakashbathula/Desktop/AA-5750-Contemporary_Issues_In_Analytics/AA-5750 Week-3/Week-3 AA-5750 Convolutional Neural Networks - How Machines Learn to See.pptx";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.author = "Chandra Prakash Bathula";
pres.title = "Week 3 · Convolutional Neural Networks";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };

// ------------------------------------------------------------------ layouts
const FOOT = { text: "AA-5750 · Week 3 · Convolutional Neural Networks", options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: GREY, fontFace: "Calibri" } };
pres.defineSlideMaster({
  title: "CONTENT", background: { color: WHITE },
  objects: [{ text: FOOT }],
  slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: GREY, align: "right" },
  placeholders: [],
});
pres.defineSlideMaster({ title: "DARK", background: { color: INK }, objects: [], slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: "9CA3AF", align: "right" } });

let secTitle = "Opening";
const section = (t) => { secTitle = t; pres.addSection({ title: t }); };

function fit(key, x, y, w, h) {
  const d = DIMS[key]; if (!d) throw new Error("no dims for " + key);
  const r = d[0] / d[1];
  let ww = w, hh = w / r;
  if (hh > h) { hh = h; ww = h * r; }
  return { x: x + (w - ww) / 2, y: y + (h - hh) / 2, w: ww, h: hh };
}
function img(s, key, x, y, w, h, alt) {
  const f = fit(key, x, y, w, h);
  s.addImage({ path: path.join(__dirname, key), ...f, altText: alt || key });
  return f;
}
function content(title, sub) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: secTitle });
  s.addText(title, { x: 0.6, y: 0.35, w: 12.1, h: 0.75, fontFace: "Cambria", fontSize: 30, bold: true, color: INK, margin: 0, isTextBox: true, valign: "middle" });
  if (sub) s.addText(sub, { x: 0.6, y: 1.1, w: 12.1, h: 0.5, fontSize: 17, italic: true, color: TEAL, margin: 0, isTextBox: true, valign: "middle" });
  return s;
}
function T(s, text, o) { s.addText(text, Object.assign({ fontFace: "Calibri", fontSize: 16, color: INK, margin: 0, isTextBox: true, valign: "top" }, o)); }
function bullets(s, items, x, y, w, h, size = 16, color = INK) {
  const runs = items.map((it, i) => {
    const o = { bullet: { indent: 16 }, breakLine: i < items.length - 1, paraSpaceAfter: 8 };
    if (Array.isArray(it)) return it.map((r, j) => ({ text: r.text, options: Object.assign({}, r.options || {}, j === 0 ? o : {}, j === it.length - 1 ? { breakLine: i < items.length - 1 } : { breakLine: false }) }));
    return [{ text: it, options: o }];
  }).flat();
  s.addText(runs, { x, y, w, h, fontFace: "Calibri", fontSize: size, color, margin: 0, isTextBox: true, valign: "top" });
}
const B = (t) => ({ text: t, options: { bold: true } });
const R = (t) => ({ text: t });
function card(s, x, y, w, h, head, body, col = TEAL, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: opts.fill || LIGHT }, line: { color: opts.fill || LIGHT }, rectRadius: 0.08 });
  T(s, head, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.45, fontSize: opts.hs || 17, bold: true, color: col });
  if (body) T(s, body, { x: x + 0.2, y: y + 0.62, w: w - 0.4, h: h - 0.75, fontSize: opts.bs || 14.5, color: INK });
}
function badge(s, x, y, n, col = AMBER, d = 0.5) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: col }, line: { color: col } });
  T(s, String(n), { x, y, w: d, h: d, fontSize: 16, bold: true, color: WHITE, align: "center", valign: "middle" });
}
function caption(s, text, x, y, w) { T(s, text, { x, y, w, h: 0.35, fontSize: 11, color: GREY, italic: true }); }
function formula(s, text, x, y, w, h = 0.7, size = 20) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: "FDF3E2" }, line: { color: "FDF3E2" }, rectRadius: 0.08 });
  T(s, text, { x: x + 0.2, y, w: w - 0.4, h, fontFace: "Cambria", fontSize: size, color: INK, valign: "middle", align: "center" });
}
function divider(num, title, sub) {
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: secTitle });
  T(s, String(num).padStart(2, "0"), { x: 0.8, y: 2.0, w: 3, h: 1.4, fontFace: "Cambria", fontSize: 80, bold: true, color: AMBER });
  T(s, title, { x: 0.8, y: 3.45, w: 11.5, h: 1.0, fontFace: "Cambria", fontSize: 40, bold: true, color: WHITE });
  if (sub) T(s, sub, { x: 0.8, y: 4.5, w: 11.0, h: 0.9, fontSize: 20, color: "C9CED6" });
  return s;
}
function table(s, rows, x, y, w, colW, o = {}) {
  const fs = o.fs || 14;
  const data = rows.map((r, i) => r.map((c) => ({ text: String(c), options: { bold: i === 0, color: i === 0 ? WHITE : INK, fill: { color: i === 0 ? TEAL : (i % 2 ? WHITE : MIST) }, fontSize: fs, fontFace: "Calibri", valign: "middle", margin: [4, 8, 4, 8] } })));
  s.addTable(data, { x, y, w, colW, border: { type: "solid", pt: 0.5, color: "D7DCE2" }, rowH: o.rowH || 0.42 });
}
const fmtM = (M, d = 2) => M.map((r) => r.map((v) => (Math.round(v * 10 ** d) / 10 ** d).toString())).map((r) => r.join("  ")).join("\n");

// =================================================================== 1. title
section("Opening");
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: secTitle });
  img(s, "fig/dog_edges.png", 6.6, 0.9, 6.4, 3.0, "The running example: a dog photo and its vertical and horizontal edge maps");
  T(s, "AA-5750 Contemporary Issues in Analytics · Week 3", { x: 0.8, y: 0.9, w: 6, h: 0.4, fontSize: 15, color: AMBER, bold: true });
  T(s, "Convolutional Neural Networks", { x: 0.8, y: 1.5, w: 6.2, h: 1.8, fontFace: "Cambria", fontSize: 44, bold: true, color: WHITE });
  T(s, "How machines learn to see: from Hubel & Wiesel's cat to a CNN you can compute by hand", { x: 0.8, y: 3.4, w: 5.8, h: 1.1, fontSize: 19, color: "C9CED6" });
  T(s, "Chandra Prakash Bathula\nFaculty, School for Professional Studies · Saint Louis University", { x: 0.8, y: 5.6, w: 8, h: 0.8, fontSize: 14, color: "9CA3AF" });
  s.addNotes("Welcome to week three. Last week we built a multilayer perceptron and trained it with backpropagation. This week we ask: what happens when the input is an image? We will follow one picture of a dog all the way through: pixels, hand-made filters, learned filters, padding and stride, colour channels, and finally a full CNN with its forward and backward pass.");
}
// 2. agenda
{
  const s = content("Week 3 agenda", "One image, followed from pixels to a trained convolutional network");
  const items = [
    ["Computer vision", "What it is, the core tasks, and where industry uses it"],
    ["A short history", "Hubel & Wiesel → Fukushima → LeCun → AlexNet"],
    ["Why an MLP fails on images", "Parameters, lost spatial structure, no shift tolerance"],
    ["Images are numbers", "Grayscale and RGB pixel values of the same image"],
    ["Convolution by hand", "Vertical and horizontal edge filters, step by step"],
    ["Learning the filters", "Random kernels, forward pass, loss, backprop, update"],
    ["Padding and stride", "Why we need them, output size, side-by-side comparison"],
    ["Colour images and the full CNN", "RGB forward and backward pass, pooling, architecture"],
  ];
  items.forEach(([h, b], i) => {
    const col = i % 2, r = Math.floor(i / 2);
    const x = 0.6 + col * 6.15, y = 1.85 + r * 1.22;
    badge(s, x, y + 0.12, i + 1, i % 2 ? TEAL : AMBER, 0.55);
    T(s, h, { x: x + 0.75, y: y + 0.02, w: 5.2, h: 0.45, fontSize: 18, bold: true });
    T(s, b, { x: x + 0.75, y: y + 0.47, w: 5.2, h: 0.5, fontSize: 14.5, color: GREY });
  });
  s.addNotes("Here is the plan. We start with what computer vision is and where it is used, then a short history from neuroscience to deep learning. Then we see exactly why last week's MLP struggles with images. From there everything is hands-on: an image as numbers, convolution by hand with edge filters, learning those filters with backpropagation, padding and stride, colour images, and a complete CNN.");
}

// =================================================================== section 1: computer vision
section("Computer vision");
divider(1, "Computer vision", "Teaching computers to turn pixels into understanding");
{
  const s = content("What is computer vision?", "The field that turns pixels into decisions: what is in an image, where, and what is happening");
  bullets(s, [
    [B("Humans: "), R("vision is effortless. We recognise a friend, read a sign, or judge a car's speed in milliseconds.")],
    [B("Computers: "), R("an image is only a grid of numbers. Every concept, from 'edge' to 'dog', must be learned from those numbers.")],
    [B("Goal: "), R("give machines the ability to identify, locate, measure and predict from images and video.")],
    [B("Why it is hard: "), R("the same object changes with viewpoint, scale, lighting, background clutter and occlusion, while the pixels change completely.")],
  ], 0.6, 1.85, 5.9, 4.6, 17);
  img(s, "img/computer_sees.jpg", 6.8, 1.8, 5.9, 4.4, "What we see versus the pixel values a computer sees");
  caption(s, "What we see vs. what the computer receives: a matrix of intensities", 6.8, 6.3, 5.9);
  s.addNotes("Computer vision is the field of getting computers to understand images and video. For us vision is effortless, but a computer receives only a grid of numbers. The challenge is that the same object produces completely different numbers when the viewpoint, lighting or background changes. Every concept has to be learned from raw pixel values.");
}
{
  const s = content("The core tasks of computer vision", "Same image, increasingly detailed questions");
  img(s, "fig/cv_tasks.png", 0.6, 1.75, 12.1, 4.1, "Classification, detection and segmentation of the same dog photo");
  const t = [["Classification", "One label per image: 'dog'. Output: class probabilities."], ["Detection", "Label + bounding box for every object. Output: boxes and classes."], ["Segmentation", "A label for every pixel. Output: a mask the size of the image."]];
  t.forEach(([h, b], i) => { T(s, h, { x: 0.8 + i * 4.05, y: 5.85, w: 3.7, h: 0.35, fontSize: 16, bold: true, color: TEAL }); T(s, b, { x: 0.8 + i * 4.05, y: 6.2, w: 3.7, h: 0.6, fontSize: 13.5, color: GREY }); });
  s.addNotes("Computer vision tasks are usually described by how detailed the answer is. Classification gives one label for the whole image. Detection adds a bounding box for each object. Segmentation labels every single pixel. Other tasks build on these: pose estimation, tracking objects in video, reading text, and generating images. The label and score here are illustrative; the mask was computed from the photo itself.");
}
{
  const s = content("Computer vision in industry", "Wherever a decision depends on what a camera sees");
  const pics = [["img/driving.jpg", "Autonomous driving", "Detect cars, pedestrians, lanes and signs in real time"], ["img/mammo.jpg", "Medical imaging", "Flag suspicious regions in mammograms, CT and X-rays"], ["img/lens.jpg", "Retail and search", "Visual search, product recognition, cashier-less checkout"], ["img/smartcity.png", "Smart cities and security", "Count vehicles, monitor traffic, detect incidents"]];
  pics.forEach(([k, h, b], i) => {
    const x = 0.6 + i * 3.08;
    img(s, k, x, 1.8, 2.85, 2.7, h);
    T(s, h, { x, y: 4.65, w: 2.85, h: 0.4, fontSize: 16, bold: true, color: TEAL });
    T(s, b, { x, y: 5.05, w: 2.85, h: 0.8, fontSize: 13.5, color: INK });
  });
  T(s, [B("Also: "), R("manufacturing defect inspection · crop and weed detection in agriculture · document and cheque OCR · face unlock · satellite imagery · sports analytics")], { x: 0.6, y: 6.1, w: 12.1, h: 0.6, fontSize: 14.5, color: INK });
  s.addNotes("Computer vision is everywhere a decision depends on a camera. Self-driving cars detect and track everything on the road. In medicine, models flag suspicious regions for radiologists. Retailers use visual search and cashier-less checkout. Cities count traffic and detect incidents. And on factory lines, cameras catch defects faster than human inspectors.");
}

// =================================================================== section 2: history
section("History");
divider(2, "A short history", "From recording single neurons in a cat's brain to ImageNet");
{
  const s = content("Hubel & Wiesel (1959–1962): how the visual cortex sees", "Neurons respond to oriented edges in a small patch of the visual field");
  img(s, "fig/hubel.png", 0.6, 1.75, 7.6, 3.0, "Orientation tuning of a simple cell: strongest firing for a vertical bar");
  caption(s, "Schematic of their finding: this neuron fires most for a vertical bar and barely at all for a horizontal one", 0.6, 4.8, 7.6);
  const c = [["Simple cells", "Fire for an edge at one orientation in one small region (receptive field).", "→ a convolution filter"], ["Complex cells", "Fire for that edge anywhere within a larger region: tolerant to small shifts.", "→ pooling"], ["Hierarchy", "Simple features combine into more complex ones in later areas.", "→ stacked layers"]];
  c.forEach(([h, b, m], i) => {
    const y = 1.75 + i * 1.62;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.55, y, w: 4.2, h: 1.45, fill: { color: LIGHT }, line: { color: LIGHT }, rectRadius: 0.08 });
    T(s, h, { x: 8.75, y: y + 0.1, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: TEAL });
    T(s, b, { x: 8.75, y: y + 0.48, w: 3.9, h: 0.6, fontSize: 13, color: INK });
    T(s, m, { x: 8.75, y: y + 1.05, w: 3.9, h: 0.35, fontSize: 13.5, bold: true, color: AMBER });
  });
  T(s, "David Hubel and Torsten Wiesel recorded single neurons in the visual cortex of cats while showing them light bars. Nobel Prize in Physiology or Medicine, 1981.", { x: 0.6, y: 5.35, w: 7.6, h: 1.0, fontSize: 14.5, color: INK });
  s.addNotes("The story starts in neuroscience. In 1959 David Hubel and Torsten Wiesel recorded from single neurons in a cat's visual cortex while projecting bars of light. They found simple cells that fire for an edge at a particular orientation in a small region, complex cells that fire for that edge anywhere nearby, and a hierarchy that builds complex features from simple ones. Those three ideas map directly onto convolution filters, pooling, and deep stacks of layers. They won the Nobel Prize in 1981.");
}
{
  const s = content("Timeline: from neurons to deep networks", "Each step kept the brain's ideas and replaced hand design with learning");
  const ev = [
    ["1959", "Hubel & Wiesel", "simple and complex cells"], ["1966", "MIT Summer Vision Project", "'solve vision in a summer'"], ["1980", "Fukushima: Neocognitron", "layered, shift-tolerant, not trained by backprop"],
    ["1989", "LeCun: backprop CNN", "learned filters read zip codes"], ["1998", "LeNet-5", "reads bank cheques at scale"], ["1999–2005", "SIFT, HOG", "hand-crafted features + SVM"],
    ["2009", "ImageNet", "millions of labelled images (Fei-Fei Li)"], ["2012", "AlexNet", "GPU CNN wins ImageNet by 10 points"], ["2015", "ResNet", "152 layers, beats human error"],
  ];
  s.addShape(pres.shapes.LINE, { x: 0.6, y: 3.9, w: 12.1, h: 0, line: { color: TEAL, width: 3 } });
  ev.forEach(([yr, h, b], i) => {
    const x = 0.75 + i * 1.38, up = i % 2 === 0;
    s.addShape(pres.shapes.OVAL, { x: x + 0.47, y: 3.77, w: 0.26, h: 0.26, fill: { color: i >= 6 ? AMBER : TEAL }, line: { color: WHITE, width: 1.5 } });
    s.addShape(pres.shapes.LINE, { x: x + 0.6, y: up ? 2.95 : 4.03, w: 0, h: 0.82, line: { color: "B8C0C9", width: 1, dashType: "dash" } });
    const ty = up ? 1.75 : 4.95;
    T(s, yr, { x: x - 0.15, y: ty, w: 1.5, h: 0.4, fontSize: 17, bold: true, color: i >= 6 ? AMBER : TEAL, align: "center" });
    T(s, h, { x: x - 0.15, y: ty + 0.4, w: 1.5, h: 0.5, fontSize: 13, bold: true, align: "center" });
    T(s, b, { x: x - 0.15, y: ty + 0.85, w: 1.5, h: 0.75, fontSize: 11.5, color: GREY, align: "center" });
  });
  s.addNotes("Here is the arc. After Hubel and Wiesel, early computer vision was optimistic: in 1966 MIT assigned 'vision' as a summer project. In 1980 Kunihiko Fukushima built the Neocognitron, a layered network with shift tolerance, but without backpropagation. In 1989 Yann LeCun trained such a network with backprop. LeNet-5 in 1998 read bank cheques. The 2000s were dominated by hand-crafted features like SIFT and HOG. Then ImageNet in 2009 and AlexNet in 2012 changed everything, and by 2015 ResNet beat the human error estimate on ImageNet.");
}
{
  const s = content("Yann LeCun and LeNet: convolution meets backpropagation", "The step that connects this week to last week");
  bullets(s, [
    [B("1989, Bell Labs: "), R("LeCun took Fukushima's layered design and trained every filter with backpropagation (Week 2) instead of designing it by hand.")],
    [B("Weight sharing: "), R("one small filter slides over the whole image, so a network for 16×16 zip-code digits needed only thousands of weights.")],
    [B("LeNet-5 (1998): "), R("convolution → subsampling → convolution → subsampling → fully connected. The template for every CNN since.")],
    [B("Real deployment: "), R("by the late 1990s LeNet-based systems were reading an estimated 10%+ of all cheques written in the US.")],
    [B("2018 Turing Award: "), R("LeCun, Hinton and Bengio, for the conceptual and engineering breakthroughs behind deep learning.")],
  ], 0.6, 1.8, 6.3, 5.0, 16);
  img(s, "img/lenet_style.jpg", 7.1, 1.9, 5.7, 3.6, "A LeNet-style CNN: convolution and pooling layers followed by fully connected layers");
  caption(s, "LeNet-style CNN on a handwritten digit: conv → pool → conv → pool → fully connected", 7.1, 5.6, 5.7);
  s.addNotes("This is the bridge to last week. Yann LeCun at Bell Labs combined the layered, brain-inspired architecture with backpropagation. Instead of hand-designing filters, every filter was learned from data. Because one small filter is shared across the whole image, the network needed very few weights. LeNet-5 became the template for every CNN since, and it was deployed to read cheques across the US.");
}
{
  const s = content("2012: deep learning wins computer vision", "ImageNet top-5 error of the winning entry, by year");
  img(s, "fig/imagenet.png", 0.6, 1.7, 7.6, 4.7, "ImageNet top-5 error by year: hand-crafted features around 26 to 28 percent, AlexNet 16.4 percent, ResNet 3.57 percent");
  card(s, 8.6, 1.75, 4.15, 2.45, "AlexNet (2012)", "Krizhevsky, Sutskever & Hinton. 8 layers (5 conv + 3 FC), 60M parameters, ReLU, dropout, data augmentation, trained on two GPUs. Error 16.4% vs 25.8% the year before.", AMBER);
  card(s, 8.6, 4.4, 4.15, 2.0, "Why it worked now", "Big labelled data (ImageNet), fast GPUs, and the training tricks from Week 2: ReLU, dropout, better initialization.", TEAL);
  s.addNotes("In 2012 AlexNet entered the ImageNet challenge and cut the error from about 26 percent to 16 percent, a jump that shocked the field. It used the same ingredients we discussed last week: ReLU, dropout, data augmentation, and GPUs. Within three years ResNet was below the estimated human error of about five percent. Since 2012, almost every vision system has been built on learned convolutional features.");
}

// =================================================================== section 3: why MLP fails
section("Why an MLP fails");
divider(3, "Why an MLP fails on images", "Last week's network meets a photograph");
{
  const s = content("Problem 1: the parameters explode", "Flatten a modest 224×224 colour photo and connect it to 1,000 neurons");
  img(s, "fig/param_compare.png", 0.6, 1.75, 6.8, 4.5, "Parameters of one MLP layer versus one convolutional layer, log scale");
  formula(s, "224 × 224 × 3 = 150,528 inputs", 7.8, 1.9, 4.9, 0.65, 19);
  formula(s, "150,528 × 1,000 + 1,000 ≈ 150.5 M weights", 7.8, 2.75, 4.9, 0.65, 19);
  bullets(s, [
    "One fully connected layer would need ~600 MB of weights (float32) before learning anything useful.",
    "More weights than images in most datasets: a recipe for overfitting.",
    "A conv layer with 64 filters of size 3×3×3 needs 1,792 parameters, whatever the image size.",
  ], 7.8, 3.75, 4.9, 2.8, 15);
  s.addNotes("First problem: size. A 224 by 224 colour photo is already 150 thousand numbers. Connect that to just 1,000 hidden neurons and one layer has 150 million weights, about 600 megabytes, more weights than most datasets have images. A convolutional layer with 64 three-by-three filters needs under two thousand parameters, and that number does not grow with the image.");
}
{
  const s = content("Problem 2: flattening throws away the picture", "Shift a digit by a few pixels and the MLP sees a different input");
  img(s, "fig/mlp_shift.png", 0.6, 1.7, 12.1, 4.3, "The same digit 7 shifted six pixels: flattened vectors barely correlate");
  bullets(s, [
    [B("Spatial structure is lost: "), R("after flattening, neighbouring pixels are just unrelated positions in a long vector.")],
    [B("No translation tolerance: "), R(`the same '7' moved 6 pixels gives vectors with correlation only ${N.shift_corr}. An MLP must relearn the digit at every position.`)],
  ], 0.6, 6.0, 12.1, 0.95, 15);
  s.addNotes("Second problem: an MLP flattens the image into one long vector, so it forgets which pixels were neighbours. And it has no notion that a shifted object is the same object. Here the same seven is moved six pixels to the right; the two input vectors have a correlation of only about 0.2. To an MLP these are different inputs, and it would need examples of the digit at every possible position.");
}
{
  const s = content("Three ideas that fix it, borrowed from the visual cortex", "Convolutional layers build these assumptions into the architecture");
  const c = [
    ["1", "Local connectivity", "Each neuron looks at a small patch (its receptive field), e.g. 3×3 pixels, not the whole image. Edges and textures are local.", "Hubel & Wiesel's receptive fields"],
    ["2", "Weight sharing", "The same filter is reused at every position. A vertical edge is a vertical edge anywhere, so one set of 9 weights covers the whole image.", "Few parameters, shift-equivariant"],
    ["3", "Hierarchy + pooling", "Stack layers: edges → textures → parts → objects. Pooling makes the response tolerant to small shifts.", "Simple → complex cells"],
  ];
  c.forEach(([n, h, b, m], i) => {
    const x = 0.6 + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.85, w: 3.85, h: 3.4, fill: { color: LIGHT }, line: { color: LIGHT }, rectRadius: 0.08 });
    badge(s, x + 0.25, 2.05, n, [AMBER, TEAL, RED][i], 0.6);
    T(s, h, { x: x + 1.0, y: 2.1, w: 2.7, h: 0.5, fontSize: 19, bold: true, color: INK });
    T(s, b, { x: x + 0.25, y: 2.85, w: 3.4, h: 1.7, fontSize: 14.5 });
    T(s, m, { x: x + 0.25, y: 4.65, w: 3.4, h: 0.4, fontSize: 13.5, bold: true, color: [AMBER, TEAL, RED][i] });
  });
  img(s, "img/hierarchy.png", 2.6, 5.4, 8.1, 1.5, "Low-level, mid-level and high-level features learned by a CNN");
  s.addNotes("CNNs fix both problems with three ideas from the visual cortex. Local connectivity: each neuron looks only at a small patch. Weight sharing: the same small filter is used at every position, which slashes parameters and means a feature is detected wherever it appears. And hierarchy with pooling: stacking layers builds edges into textures, parts and objects, as in this picture of learned features at three depths.");
}

// =================================================================== section 4: images are numbers
section("Images are numbers");
divider(4, "Images are numbers", "The same photo as a grayscale matrix and as an RGB tensor");
{
  const s = content("A grayscale image is a matrix", `Our running example: ${N.gray_shape[0]} × ${N.gray_shape[1]} pixels, one intensity per pixel`);
  img(s, "fig/gray_pixels.png", 0.6, 1.7, 8.6, 3.9, "The dog in grayscale, a zoom on the eye, and the 8 by 8 block of pixel values");
  bullets(s, [
    [B("Shape: "), R(`H × W = ${N.gray_shape[0]} × ${N.gray_shape[1]} = ${(N.gray_shape[0] * N.gray_shape[1]).toLocaleString("en-US")} numbers.`)],
    [B("Values: "), R("integers 0 (black) to 255 (white), stored as 8-bit unsigned integers.")],
    [B("Before training: "), R("scale to 0–1 by dividing by 255 (and often standardize), exactly like the inputs in Week 2.")],
    [B("Notice: "), R("the dark eye is a block of small numbers next to larger fur values. An edge is just a jump in the numbers.")],
  ], 9.45, 1.8, 3.35, 5.0, 14.5);
  s.addNotes("To a computer, a grayscale image is just a matrix. Our dog is about 500 by 560 pixels, so roughly 280 thousand numbers, each between 0 for black and 255 for white. Here I zoom into the eye: the dark pupil is a block of small numbers next to brighter fur. That jump in the numbers is what we will call an edge. Before training we divide by 255 so the values lie between 0 and 1.");
}
{
  const s = content("A colour image is a 3-channel tensor", "The same photo split into red, green and blue intensity maps");
  img(s, "fig/rgb_channels.png", 0.6, 1.7, 12.1, 3.6, "The dog photo and its red, green and blue channels");
  const [r, g, b] = N.rgb_pixel;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.55, w: 1.1, h: 1.1, fill: { color: [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("").toUpperCase() }, line: { color: "D7DCE2" }, rectRadius: 0.08 });
  T(s, [B("One fur pixel = three numbers: "), R(`(R, G, B) = (${r}, ${g}, ${b}). High red, medium green, low blue gives golden.`)], { x: 1.95, y: 5.55, w: 5.2, h: 1.1, fontSize: 15, valign: "middle" });
  bullets(s, [
    `Shape H × W × 3 = ${N.dog_shape[0]} × ${N.dog_shape[1]} × 3 = ${(N.dog_shape[0] * N.dog_shape[1] * 3).toLocaleString("en-US")} numbers.`,
    "PyTorch stores it channels-first: tensor of shape (3, H, W); a batch is (B, 3, H, W).",
  ], 7.5, 5.55, 5.25, 1.3, 14.5);
  s.addNotes("A colour image has three channels: red, green and blue, each its own matrix of 0 to 255 values. Notice the dog is bright in the red channel and darker in blue, which is why it looks golden. One fur pixel is a triple like 236, 185, 139. So the image is a three-dimensional tensor of height by width by three. PyTorch puts the channel dimension first.");
}

// =================================================================== section 5: convolution by hand
section("Convolution by hand");
divider(5, "Convolution by hand", "Slide, multiply, sum: with hand-designed edge filters");
{
  const s = content("The convolution operation", "Slide a small filter (kernel) over the image; at each position multiply element-wise and add up");
  formula(s, "Y[i, j]  =  Σₘ Σₙ  X[i + m, j + n] · K[m, n]  +  b", 0.6, 1.8, 7.0, 0.8, 22);
  bullets(s, [
    [B("Input X: "), R("a 6×6 image: dark background (0) with a bright square (1) in the lower right.")],
    [B("Kernel K: "), R("a 3×3 grid of weights. This one subtracts the left column from the right column: a vertical-edge detector.")],
    [B("Output Y: "), R("a feature map. Each value measures how strongly the pattern in K appears at that location.")],
    [B("Size: "), R("a 6×6 input and 3×3 kernel give a (6 − 3 + 1) = 4×4 output.")],
  ], 0.6, 2.85, 7.0, 3.6, 15.5);
  img(s, "fig/conv_step1.png", 7.8, 1.8, 5.0, 2.4, "First position of the 3 by 3 window and the first output value");
  card(s, 7.8, 4.45, 5.0, 2.0, "Deep-learning convention", "Strictly this is cross-correlation (the kernel is not flipped). Since the kernel is learned, the flip does not matter, and every framework calls it 'convolution'.", GREY, { bs: 13.5 });
  s.addNotes("Here is the operation itself. We place a three-by-three kernel on the top-left of the image, multiply each pixel by the weight on top of it, add the nine products, and write the result in the output. Then we slide one pixel and repeat. This kernel has minus ones on the left and plus ones on the right, so it measures how much brighter the right side of the window is than the left: a vertical edge detector. A six-by-six image gives a four-by-four output.");
}
{
  const s = content("Step by step: one output value", "Window at row 1, column 1 (orange) times the vertical filter");
  img(s, "fig/conv_step2.png", 0.6, 1.7, 12.1, 3.5, "Window at row 1 column 1 multiplied by the vertical filter gives 2");
  const w = N.step2_window;
  T(s, [B("Window: "), R(w.map((r) => "[" + r.join(", ") + "]").join("  ")), R("     Kernel rows: [−1, 0, 1]")], { x: 0.6, y: 5.35, w: 12.1, h: 0.4, fontSize: 16 });
  formula(s, "(−1·0 + 0·0 + 1·0)  +  (−1·0 + 0·1 + 1·1)  +  (−1·0 + 0·1 + 1·1)  =  0 + 1 + 1  =  2", 0.6, 5.85, 12.1, 0.75, 20);
  s.addNotes("Let us do one value fully by hand. With the window at row one, column one, the top row of the window is all zeros, contributing zero. The middle row is 0, 1, 1: minus one times zero, plus zero times one, plus one times one, gives one. The bottom row also gives one. Total: two. The window straddles the left edge of the bright square, so the output is positive.");
}
{
  const s = content("The full feature map: vertical edges light up", "Large values exactly where the image goes from dark (left) to bright (right)");
  img(s, "fig/conv_vertical.png", 0.6, 1.7, 8.6, 3.0, "Full vertical-edge feature map of the 6 by 6 image");
  bullets(s, [
    [B("Columns 0–1: "), R("the window straddles the left edge of the square → 1, 2, 3, 3.")],
    [B("Columns 2–3: "), R("the window is entirely inside the square or the background → 0. Flat regions give no response.")],
    [B("Top rows are smaller "), R("because the square only partly enters the window.")],
    [B("Sign matters: "), R("bright-to-dark would give negative values. The sign encodes the edge direction.")],
  ], 9.45, 1.8, 3.35, 4.9, 14.5);
  formula(s, `Y = ${JSON.stringify(N.Yv).replace(/\],\[/g, "]  [").replace(/^\[|\]$/g, "")}`, 0.6, 5.0, 8.6, 0.7, 18);
  s.addNotes("Here is the whole feature map. The left two columns light up with values from one to three, exactly where the image changes from dark to bright going left to right. Where the window sits inside a flat region, either all background or all square, the left and right columns cancel and the output is zero. So the filter has detected the vertical edge and ignored everything else.");
}
{
  const s = content("Rotate the filter: horizontal edges light up", "The transpose of the vertical filter subtracts the top row from the bottom row");
  img(s, "fig/conv_horizontal.png", 0.6, 1.7, 8.6, 3.0, "Horizontal-edge feature map of the same image");
  bullets(s, [
    "Now the top two rows respond (dark above, bright below), and the bottom rows are zero.",
    "Same image, different filter, different feature map. Each filter asks one question about the image.",
    "A conv layer applies many filters at once and stacks their maps: 32 filters → 32 feature maps.",
  ], 9.45, 1.8, 3.35, 4.9, 14.5);
  formula(s, `Y = ${JSON.stringify(N.Yh).replace(/\],\[/g, "]  [").replace(/^\[|\]$/g, "")}`, 0.6, 5.0, 8.6, 0.7, 18);
  s.addNotes("If we transpose the kernel, putting the minus ones on the top row and plus ones on the bottom, it detects horizontal edges instead. Now the top rows respond, where the image goes from dark above to bright below. Same image, different filter, different feature map. A real convolutional layer applies dozens of filters at once and stacks all their feature maps.");
}
{
  const s = content("The same two filters on the real photograph", "Red: dark→bright edge   ·   Blue: bright→dark edge   ·   White: no edge");
  img(s, "fig/dog_edges.png", 0.6, 1.7, 12.1, 4.2, "Grayscale dog and its vertical-edge and horizontal-edge feature maps");
  T(s, "The vertical filter highlights the legs and the outline of the body; the horizontal filter highlights the top of the head, the back and the paws. Nine numbers, applied at every one of ~277,000 positions.", { x: 0.6, y: 6.0, w: 12.1, h: 0.8, fontSize: 15.5 });
  s.addNotes("Now the same two filters on the actual photo. The vertical filter picks out the legs and the sides of the body, while the horizontal filter picks out the top of the head, the back, and the paws. Remember this is just nine numbers applied at every position in the image.");
}
{
  const s = content("Other hand-designed filters", "Before deep learning, engineers designed kernels like these by hand");
  img(s, "fig/classic_filters.png", 0.6, 1.65, 8.4, 3.8, "Identity, box blur, sharpen and Laplacian kernels applied to the dog's head");
  card(s, 9.3, 1.75, 3.45, 2.2, "Classical computer vision", "Edge, blur, sharpen and corner detectors, combined into features like SIFT and HOG, then fed to an SVM.", TEAL, { bs: 13.5 });
  card(s, 9.3, 4.15, 3.45, 2.3, "The catch", "Which filters? How many? In what combination? For 'dog vs. cat' nobody knows. So let the network learn the numbers.", RED, { bs: 13.5 });
  s.addNotes("Engineers designed many such kernels by hand: blurring, sharpening, Laplacian edge detection. Classical computer vision combined them into features like SIFT and HOG and fed those to a classifier. But for a task like telling a dog from a cat, nobody knows which filters are needed. So the key idea of CNNs is: treat the nine numbers as weights and learn them with backpropagation.");
}

// =================================================================== section 6: learning filters
section("Learning the filters");
divider(6, "Learning the filters", "Random kernels, a loss, and backpropagation: the Week-2 loop, now with convolution");
{
  const s = content("The kernel values are just weights", "Same training loop as Week 2: only the forward and backward formulas change");
  const steps = [["1", "Initialize", "Kernel K and bias b random (He init)"], ["2", "Forward", "Y = X ⋆ K + b, then activation"], ["3", "Loss", "Compare output with target: L"], ["4", "Backward", "dL/dK, dL/db, dL/dX by the chain rule"], ["5", "Update", "K ← K − η · dL/dK"]];
  steps.forEach(([n, h, b], i) => {
    const x = 0.6 + i * 2.48;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.95, w: 2.25, h: 2.0, fill: { color: i === 3 ? "FDF3E2" : LIGHT }, line: { color: i === 3 ? "FDF3E2" : LIGHT }, rectRadius: 0.08 });
    badge(s, x + 0.2, 2.1, n, i === 3 ? AMBER : TEAL, 0.5);
    T(s, h, { x: x + 0.85, y: 2.13, w: 1.35, h: 0.45, fontSize: 17, bold: true });
    T(s, b, { x: x + 0.2, y: 2.8, w: 1.9, h: 1.0, fontSize: 13.5, color: INK });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.27, y: 2.8, w: 0.2, h: 0.3, fill: { color: "B8C0C9" }, line: { color: "B8C0C9" } });
  });
  bullets(s, [
    [B("Toy goal for the next slides: "), R("start from a random 3×3 kernel and see whether gradient descent can rediscover the vertical-edge filter.")],
    [B("Target: "), R("the feature map the hand-made vertical filter produces. Loss: L = ½ Σ (Y − T)².")],
    [B("In a real CNN "), R("the target is not a feature map but the class label; the gradient arrives from the layers above. The formulas are identical.")],
  ], 0.6, 4.35, 12.1, 2.4, 16);
  s.addNotes("The crucial step: the nine numbers in the kernel are just weights, exactly like the weights of an MLP. We initialize them randomly, run a forward pass, compute a loss, backpropagate, and update. As a toy experiment, we will start from a random kernel and ask gradient descent to reproduce the vertical edge map. In a real network the gradient comes from the classification loss above, but the formulas are the same.");
}
{
  const s = content("Forward pass with a random kernel", "A 4×4 patch, a random 3×3 kernel, a 2×2 output, and the target edge map");
  img(s, "fig/bp_forward.png", 0.6, 1.7, 12.1, 3.2, "Input X, random kernel K, output Y and target T");
  formula(s, `Y = X ⋆ K = ${fmtM(N.Y0).replace(/\n/g, "  |  ")}       T = ${fmtM(N.T, 0).replace(/\n/g, "  |  ")}`, 0.6, 5.1, 12.1, 0.65, 18);
  formula(s, `L = ½ Σ (Y − T)² = ½ [(0.1 − 3)² + (0.3 − 2)² + (0.4 − 3)² + (0.4 − 1)²] = ${N.L0}`, 0.6, 5.95, 12.1, 0.65, 18);
  s.addNotes("Here is the forward pass on a small four-by-four patch. The kernel is random, so its output, 0.1, 0.3, 0.4, 0.4, is nothing like the target edge map of 3, 2, 3, 1 that the vertical filter would produce. The squared-error loss is 9.21. Now we need the gradient of this loss with respect to each of the nine kernel weights.");
}
{
  const s = content("Backward pass 1: gradient for the kernel", "dL/dK is the input convolved with the output gradient");
  img(s, "fig/bp_dK.png", 0.6, 1.7, 7.8, 3.3, "Input X convolved with dL/dY gives dL/dK");
  formula(s, "∂L/∂K[m, n] = Σᵢ Σⱼ ∂L/∂Y[i, j] · X[i + m, j + n]   →   dL/dK = X ⋆ dL/dY", 0.6, 5.2, 12.1, 0.7, 19);
  bullets(s, [
    [B("Why: "), R("weight K[m,n] touched input X[i+m, j+n] at every output position (i, j), so its gradient sums over all of them (multiply-gate rule from Week 2).")],
    [B("Example, top-right weight: "), R("X[0:2, 2:4] = all ones, so dL/dK[0,2] = −2.9 − 1.7 − 2.6 − 0.6 = −7.8.")],
    [B("Bias: "), R(`dL/db = Σ dL/dY = ${N.db}.`)],
  ], 8.65, 1.8, 4.1, 3.3, 14);
  T(s, "dL/dY = Y − T is the error at each output position. Negative everywhere: every output is too small.", { x: 0.6, y: 6.1, w: 12.1, h: 0.5, fontSize: 14.5, color: GREY, italic: true });
  s.addNotes("To get the gradient for each kernel weight, remember the multiply-gate rule from week two: the gradient of a product with respect to one factor is the other factor. Each kernel weight multiplied a different input pixel at every output position, so its gradient is the sum over positions of the output error times the pixel it touched. That sum is itself a convolution: the input convolved with the output gradient. For the top-right weight, all four pixels it touched are ones, so its gradient is the sum of the errors, minus 7.8.");
}
{
  const s = content("Backward pass 2: gradient for the input", "Needed to keep backpropagating into earlier layers");
  img(s, "fig/bp_dX.png", 0.6, 1.7, 8.2, 3.6, "Zero-padded dL/dY convolved with the kernel rotated 180 degrees gives dL/dX");
  formula(s, "dL/dX = full convolution of dL/dY with K rotated 180°", 0.6, 5.5, 8.2, 0.7, 19);
  bullets(s, [
    "Each input pixel influenced up to 9 outputs; its gradient collects the error from each, weighted by the kernel entry that connected them.",
    "Implementation: zero-pad dL/dY by k − 1, flip the kernel, and slide it as usual.",
    "Size check: 2×2 gradient, padded to 6×6, with a 3×3 kernel → 4×4, the size of X.",
    "In this toy example X is the image, so we do not need dL/dX; in a deep CNN it becomes the dL/dY of the layer below.",
  ], 9.05, 1.8, 3.7, 5.0, 13.5);
  s.addNotes("The second gradient tells us how the loss changes with each input pixel. We need it to keep backpropagating into earlier layers. Each pixel contributed to several outputs, so its gradient collects their errors, each weighted by the kernel value that connected them. The neat result is that this is a full convolution of the output gradient with the kernel rotated by 180 degrees. In a deep network, this becomes the incoming gradient for the layer below.");
}
{
  const s = content("Update: one step of gradient descent", `η = 0.05: the loss falls from ${N.L0} to ${N.L1} in a single step`);
  img(s, "fig/bp_update.png", 0.6, 1.7, 8.6, 3.0, "Kernel minus 0.05 times its gradient gives the updated kernel");
  formula(s, "K ← K − η · dL/dK          b ← b − η · dL/db", 0.6, 4.95, 8.6, 0.7, 20);
  bullets(s, [
    `Bias: 0 − 0.05 × (${N.db}) = ${N.b1}.`,
    `New output Y = ${fmtM(N.Y1).replace(/\n/g, " | ")}, much closer to T = 3 | 2 | 3 | 1.`,
    "The right-hand column of K grew the most: the kernel is starting to look for 'bright on the right'.",
    "Repeat for many steps (and many images) and the kernel converges.",
  ], 9.45, 1.8, 3.35, 4.9, 14);
  s.addNotes("Now we update every weight by subtracting the learning rate times its gradient. After one step with a learning rate of 0.05, the loss drops from 9.2 to 2.5. Look at the updated kernel: the right-hand column grew the most, because those weights touched the bright pixels. The kernel is starting to look for brightness on the right. Repeat this and it converges.");
}
{
  const s = content("From random to edge detector on the real photo", "400 steps of Adam: the random kernel becomes the vertical-edge filter");
  img(s, "fig/learn_filter.png", 0.6, 1.7, 12.1, 4.3, "Kernel and its output at steps 0, 25, 100 and 400, and the loss curve");
  const K = N.learn_final_K.map((r) => r.map((v) => v.toFixed(2)).join("  ")).join("   |   ");
  T(s, [B("Learned kernel at step 400: "), R(K), R("   ≈   −1  0  1  |  −1  0  1  |  −1  0  1")], { x: 0.6, y: 6.05, w: 12.1, h: 0.4, fontSize: 15 });
  caption(s, `Loss ${N.learn_loss0.toFixed(3)} → ${N.learn_lossN.toExponential(1)}. Plain SGD gets there too, but far more slowly on this ill-conditioned problem: the optimizer lesson from Week 2.`, 0.6, 6.45, 12.1);
  s.addNotes("Now the full experiment on the real photograph. We start from random numbers and train with Adam for 400 steps. At step zero the output is meaningless. By step 25 an outline appears, and by step 400 the kernel is almost exactly minus one, zero, one in every row: the vertical edge filter we designed by hand. Backpropagation rediscovered it from data alone. In a real CNN nobody tells the network which filters to learn; it finds whatever filters reduce the classification loss.");
}
{
  const s = content("What real CNNs learn", "Trained on millions of images, early filters look like Hubel & Wiesel's simple cells");
  img(s, "img/hierarchy.png", 0.6, 1.8, 7.8, 3.2, "Low-, mid- and high-level features learned by a CNN");
  bullets(s, [
    [B("Layer 1: "), R("oriented edges and colour blobs, like the filters we just built by hand.")],
    [B("Middle layers: "), R("textures, corners, repeated patterns: combinations of edges.")],
    [B("Deep layers: "), R("parts and whole objects: eyes, wheels, faces.")],
    [B("Nobody designed these. "), R("They emerge because they reduce the loss on the task.")],
  ], 8.7, 1.85, 4.05, 4.8, 15);
  s.addNotes("When a CNN is trained on millions of images, its first-layer filters look like edge and colour detectors, strikingly similar to the simple cells Hubel and Wiesel found. Middle layers combine edges into textures and corners, and deep layers respond to parts and whole objects. None of this is designed; it emerges from minimizing the loss.");
}

// =================================================================== section 7: padding and stride
section("Padding and stride");
divider(7, "Padding and stride", "Controlling the size of the output, and why it matters");
{
  const s = content("Problem 1: every convolution shrinks the image", "A k×k kernel on an n×n input gives an (n − k + 1)×(n − k + 1) output");
  img(s, "fig/shrink.png", 0.6, 1.7, 7.0, 4.6, "Feature-map width after successive 3 by 3 convolutions with and without padding");
  bullets(s, [
    "6×6 with a 3×3 kernel → 4×4. Every 3×3 layer removes a 1-pixel border.",
    "A 32×32 image after 10 such layers is only 12×12; after 15 layers, 2×2.",
    "Deep networks (ResNet has 152 layers) would run out of image long before the end.",
    "With padding = 1 the width stays 32 at every layer.",
  ], 7.9, 1.85, 4.85, 4.5, 15.5);
  s.addNotes("First problem: every convolution shrinks the image. A three-by-three kernel removes a one-pixel border, so six by six becomes four by four. Stack ten such layers on a 32 by 32 image and you are down to twelve by twelve. A 150-layer network would run out of image. Padding fixes this.");
}
{
  const s = content("Problem 2: border pixels are barely used", "How many 3×3 windows cover each pixel of a 6×6 image");
  img(s, "fig/padding_coverage.png", 0.6, 1.7, 8.0, 3.8, "Coverage counts per pixel without and with padding");
  bullets(s, [
    "Without padding a corner pixel is seen by 1 window; a central pixel by 9.",
    "Information at the image border, often where objects are cut off, has little influence on the output.",
    "With padding = 1, every original pixel is covered by at least 4 windows, and 9 in the interior.",
  ], 8.9, 1.85, 3.85, 4.5, 15.5);
  s.addNotes("Second problem: the border is underused. Without padding, a corner pixel is included in just one window, while a central pixel is included in nine. Anything near the edge of the image barely influences the output. With one ring of padding, corner pixels are covered four times and the interior nine times.");
}
{
  const s = content("Padding: add a border of zeros", "Padding p = (k − 1)/2 keeps the output the same size as the input ('same' padding)");
  img(s, "fig/padding_same.png", 0.6, 1.7, 8.2, 3.6, "6 by 6 image padded to 8 by 8 and the 6 by 6 output");
  card(s, 9.1, 1.75, 3.65, 1.55, "'valid' (p = 0)", "No padding. Output shrinks: 6×6 → 4×4.", GREY, { bs: 14 });
  card(s, 9.1, 3.45, 3.65, 1.55, "'same' (p = 1 for 3×3)", "One ring of zeros. Output stays 6×6.", TEAL, { bs: 14 });
  card(s, 9.1, 5.15, 3.65, 1.55, "Side effect", "Zeros create a fake edge where the bright square meets the border (right column, negative values).", RED, { bs: 13 });
  T(s, "Our notebook uses nn.Conv2d(..., kernel_size=3, padding=1): 28×28 in, 28×28 out.", { x: 0.6, y: 5.55, w: 8.2, h: 0.5, fontSize: 15, italic: true, color: TEAL });
  s.addNotes("Padding adds a border of zeros around the image. For a three-by-three kernel, one ring of zeros keeps the output the same size as the input; this is called same padding. Without padding is called valid. One side effect is visible on the right: where the bright square touches the border, the zeros create an artificial edge. Reflect padding can avoid that. Our notebook uses padding one, so 28 by 28 stays 28 by 28.");
}
{
  const s = content("Stride: how far the window moves each step", "Stride 2 skips every other position and halves the output size");
  img(s, "fig/stride.png", 0.6, 1.7, 8.0, 3.7, "First three window positions with stride 1 and stride 2 on a 7 by 7 grid");
  bullets(s, [
    [B("Stride 1: "), R("move one pixel at a time. 7×7 input, 3×3 kernel → 5×5 output.")],
    [B("Stride 2: "), R("move two pixels. Same input → 3×3 output.")],
    [B("Why use it: "), R("downsample the feature map, enlarge the receptive field of later layers, and cut computation by about s² (4× for stride 2).")],
    [B("Trade-off: "), R("fine detail between window positions is skipped.")],
  ], 8.9, 1.85, 3.85, 4.9, 15);
  s.addNotes("Stride is how far the window jumps each step. With stride one we visit every position; with stride two we skip every other one, so the output is roughly half the size in each direction and the computation drops by about four times. Strided convolutions are a common way to downsample, as an alternative to pooling, at the cost of skipping fine detail.");
}
{
  const s = content("Output size: one formula for every case", "Compare padding and stride settings on the same inputs");
  formula(s, "output  =  ⌊ (n + 2p − k) / s ⌋  +  1", 0.6, 1.75, 6.0, 0.8, 24);
  T(s, "n = input size · k = kernel size · p = padding · s = stride", { x: 0.6, y: 2.65, w: 6.0, h: 0.4, fontSize: 14, color: GREY, align: "center" });
  table(s, [
    ["Input", "Kernel", "Padding", "Stride", "Output", "Typical use"],
    ["6×6", "3×3", "0", "1", "4×4", "'valid': shrinks"],
    ["6×6", "3×3", "1", "1", "6×6", "'same': keeps size"],
    ["6×6", "3×3", "0", "2", "2×2", "downsample, loses border"],
    ["6×6", "3×3", "1", "2", "3×3", "downsample, keeps border"],
    ["28×28", "3×3", "1", "1", "28×28", "our notebook's conv layers"],
    ["224×224", "3×3", "1", "2", "112×112", "strided downsampling"],
    ["224×224", "7×7", "3", "2", "112×112", "ResNet's first layer"],
  ], 0.6, 3.25, 12.1, [1.4, 1.2, 1.3, 1.2, 1.5, 5.5], { fs: 14.5, rowH: 0.42 });
  card(s, 6.9, 1.75, 5.8, 1.3, "Worked: 6×6, k = 3, p = 1, s = 2", "⌊(6 + 2 − 3) / 2⌋ + 1 = ⌊2.5⌋ + 1 = 3  →  3×3 output", AMBER, { bs: 15 });
  s.addNotes("All of this collapses into one formula: output equals input plus two times padding minus kernel, divided by stride, rounded down, plus one. The table compares settings. Six by six with no padding gives four by four; with padding one, six by six. Add stride two and you get two by two or three by three. The ResNet stem uses a seven-by-seven kernel with padding three and stride two to halve a 224 image to 112.");
}

// =================================================================== section 8: RGB
section("Colour images");
divider(8, "Colour images: forward and backward", "The same operation, with a kernel as deep as the input");
{
  const s = content("Convolution on RGB: the kernel has depth 3", "A 3×3×3 kernel produces one 2-D feature map; K filters produce K maps");
  // native diagram: three channel squares, kernel stack, output map
  const chans = [["R", "E8B4B4", RED], ["G", "B9D8C2", "2E7D4F"], ["B", "B8CCE4", "1C5FA8"]];
  chans.forEach(([nm, fill, line], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 0.9 + i * 0.35, y: 1.95 + i * 0.35, w: 2.6, h: 2.6, fill: { color: fill }, line: { color: line, width: 1.5 } });
    T(s, nm, { x: 0.95 + i * 0.35, y: 1.98 + i * 0.35, w: 0.4, h: 0.35, fontSize: 14, bold: true, color: line });
  });
  T(s, "input H × W × 3", { x: 0.9, y: 5.0, w: 3.4, h: 0.4, fontSize: 14, bold: true, align: "center" });
  T(s, "⋆", { x: 4.2, y: 3.0, w: 0.6, h: 0.8, fontSize: 36, align: "center" });
  chans.forEach(([nm, fill, line], i) => s.addShape(pres.shapes.RECTANGLE, { x: 5.0 + i * 0.22, y: 2.75 + i * 0.22, w: 1.0, h: 1.0, fill: { color: fill }, line: { color: line, width: 1.5 } }));
  T(s, "kernel 3 × 3 × 3\n(27 weights + 1 bias)", { x: 4.6, y: 4.3, w: 2.3, h: 0.7, fontSize: 13.5, bold: true, align: "center" });
  T(s, "=", { x: 6.9, y: 3.0, w: 0.6, h: 0.8, fontSize: 34, align: "center" });
  s.addShape(pres.shapes.RECTANGLE, { x: 7.6, y: 2.45, w: 2.0, h: 2.0, fill: { color: "FDF3E2" }, line: { color: AMBER, width: 1.5 } });
  T(s, "one feature map\n(H′ × W′ × 1)", { x: 7.35, y: 4.6, w: 2.5, h: 0.7, fontSize: 13.5, bold: true, align: "center" });
  bullets(s, [
    "Each kernel slice convolves its own channel; the three results are added, plus one bias.",
    "Kernel depth always equals input depth: 3 for RGB, 32 if the previous layer had 32 filters.",
    "Use K filters to get K feature maps: output depth = number of filters.",
  ], 10.0, 1.9, 2.8, 4.6, 14.5);
  formula(s, "Y[i, j] = Σ_c Σₘ Σₙ X[c, i + m, j + n] · K[c, m, n] + b", 0.6, 5.7, 9.0, 0.7, 19);
  s.addNotes("For a colour image the kernel gets a third dimension matching the three channels. A three-by-three-by-three kernel has 27 weights. Each slice is convolved with its own channel, and the three results are summed together with one bias, producing one two-dimensional feature map. To get many feature maps we use many such kernels. The kernel's depth always equals the input's depth.");
}
{
  const s = content("Forward pass on an RGB patch", "A 3×3 patch of golden fur, a 2×2×3 kernel, a 2×2 output");
  img(s, "fig/rgb_conv.png", 0.6, 1.65, 8.4, 5.2, "R, G and B channels convolved with their kernel slices and summed with the bias");
  T(s, "Output at (0, 0), the orange windows:", { x: 9.25, y: 1.8, w: 3.5, h: 0.4, fontSize: 15, bold: true });
  bullets(s, [
    "R: 0.9·1 + 0.8·0 + 0.9·0 + 0.7·(−1) = 0.20",
    "G: 0.7·0.5 + 0.6·0 + 0.7·0 + 0.5·(−0.5) = 0.10",
    "B: 0.4·0 + 0.3·1 + 0.4·(−1) + 0.3·0 = −0.10",
  ], 9.25, 2.3, 3.5, 2.0, 14);
  formula(s, "0.20 + 0.10 − 0.10 + 0.1 = 0.30", 9.25, 4.4, 3.5, 0.7, 17);
  T(s, "The blue channel is nearly flat in this patch, so its slice contributes almost nothing.", { x: 9.25, y: 5.3, w: 3.5, h: 1.0, fontSize: 13.5, color: GREY, italic: true });
  s.addNotes("Here is the forward pass with numbers. Each channel of this fur patch is convolved with its own kernel slice. For the top-left output: the red slice gives 0.2, green gives 0.1, blue gives minus 0.1. Add them and the bias of 0.1 and we get 0.3. The other three outputs are computed the same way, giving the two-by-two feature map.");
}
{
  const s = content("Many filters, and how to count parameters", "Each filter: k × k × C_in weights + 1 bias");
  formula(s, "parameters = (k · k · C_in + 1) · C_out", 0.6, 1.8, 6.5, 0.8, 22);
  table(s, [
    ["Layer", "Input", "Filters", "Parameters"],
    ["RGB photo, 64 filters 3×3", "224×224×3", "64", "(9·3 + 1)·64 = 1,792"],
    ["Notebook conv1", "28×28×1", "32", "(9·1 + 1)·32 = 320"],
    ["Notebook conv2", "14×14×32", "64", "(9·32 + 1)·64 = 18,496"],
    ["MLP on the same photo", "150,528", "1,000", "150,529,000"],
  ], 0.6, 2.9, 7.6, [2.6, 1.6, 1.0, 2.4], { fs: 14 });
  bullets(s, [
    "Parameters do not depend on image size: the same layer works on 28×28 or 1024×1024.",
    "Output depth = number of filters: 64 filters → 64 feature maps, each a different detector.",
    "The next layer's kernels are 3×3×64: they combine all 64 maps.",
  ], 8.6, 1.9, 4.15, 4.8, 15);
  s.addNotes("A layer with many filters simply has many kernels. Each kernel has k times k times the input depth weights, plus a bias. So 64 three-by-three filters on an RGB image have 1,792 parameters. Our notebook's second convolution has 18,496. Compare that with 150 million for the MLP. And the count does not depend on the image size at all.");
}
{
  const s = content("Backward pass on RGB: one gradient, three slices", "The output gradient is shared; each channel gets its own kernel and input gradient");
  img(s, "fig/rgb_backward.png", 0.6, 1.65, 7.8, 5.1, "Per-channel kernel gradients and input gradients from a shared output gradient");
  formula(s, "dL/dK_c = X_c ⋆ dL/dY", 8.7, 1.8, 4.05, 0.65, 18);
  formula(s, "dL/dX_c = full(dL/dY, rot180 K_c)", 8.7, 2.6, 4.05, 0.65, 16);
  formula(s, `dL/db = Σ dL/dY = ${N.dbr}`, 8.7, 3.4, 4.05, 0.65, 18);
  T(s, [B("Worked: "), R("dL/dK_R[0,0] = 0.9·0.5 + 0.8·(−0.2) + 0.9·0.1 + 0.7·0.3 = 0.59")], { x: 8.7, y: 4.25, w: 4.05, h: 0.8, fontSize: 14 });
  T(s, "Exactly the grayscale formulas, applied to each channel separately. The input gradients of the 3 channels flow back to the previous layer.", { x: 8.7, y: 5.15, w: 4.05, h: 1.2, fontSize: 14, color: GREY, italic: true });
  s.addNotes("Backpropagation through an RGB convolution reuses exactly the grayscale formulas, one channel at a time. The output gradient is shared. Each kernel slice gets its gradient by convolving its own channel with the output gradient; for the red slice's top-left weight that is 0.59. Each channel's input gradient is the full convolution with its own rotated slice. And the bias gradient is just the sum of the output gradient.");
}

// =================================================================== section 9: full CNN
section("The full CNN");
divider(9, "The full CNN", "ReLU, pooling, and the architecture in this week's notebook");
{
  const s = content("ReLU and max pooling", "Non-linearity, then downsampling with tolerance to small shifts");
  img(s, "fig/pool_fwd.png", 0.6, 1.75, 6.6, 3.0, "4 by 4 feature map max-pooled to 2 by 2");
  bullets(s, [
    [B("ReLU after every convolution: "), R("max(0, z), applied pixel by pixel. Keeps positive evidence, zeroes the rest (Week 2).")],
    [B("Max pooling 2×2, stride 2: "), R("keep the largest value in each block. 4×4 → 2×2: a quarter of the values, no parameters.")],
    [B("Why: "), R("smaller maps for the next layer, a larger receptive field, and robustness: if the edge moves by one pixel, the max is often unchanged. These are Hubel & Wiesel's complex cells.")],
  ], 7.5, 1.85, 5.25, 4.9, 15);
  s.addNotes("After each convolution comes a ReLU, exactly as in week two. Then usually a pooling layer. Max pooling with a two-by-two window and stride two keeps the largest value in each block, so a four-by-four map becomes two-by-two. It has no parameters. It shrinks the maps, enlarges the receptive field, and makes the network tolerant to small shifts, which is the role of the complex cells Hubel and Wiesel described.");
}
{
  const s = content("Backward through pooling and ReLU", "Both are routers: the gradient goes only where the forward pass let the signal through");
  img(s, "fig/pool_bwd.png", 0.6, 1.75, 7.2, 3.3, "Upstream gradient routed to the positions of the maxima");
  bullets(s, [
    [B("Max pooling: "), R("only the winning position affected the output, so it receives the whole gradient; the other three get 0 (Week 2's max-gate rule).")],
    [B("ReLU: "), R("gradient passes unchanged where the input was positive and is 0 where it was negative.")],
    [B("Full chain for one conv block: "), R("pool ← ReLU ← conv: route, gate, then dL/dK = X ⋆ dL/dY and dL/dX = full conv with rot180 K.")],
  ], 8.1, 1.85, 4.65, 4.9, 15);
  s.addNotes("Backpropagation through pooling is simple: only the position that won the max affected the output, so it receives the gradient and the others get zero. That is the max-gate rule from week two. ReLU is similar: the gradient passes through where the input was positive and stops where it was negative. Then we reach the convolution and apply the two formulas we derived.");
}
{
  const s = content("The CNN in this week's notebook", "FashionMNIST: 28×28 grayscale clothing images, 10 classes");
  const blocks = [["Input", "28×28×1", "D7DCE2"], ["Conv 3×3, 32\npad 1 + ReLU", "28×28×32", "B8CCE4"], ["MaxPool 2×2", "14×14×32", "FDE2B8"], ["Conv 3×3, 64\npad 1 + ReLU", "14×14×64", "B8CCE4"], ["MaxPool 2×2", "7×7×64", "FDE2B8"], ["Flatten", "3,136", "D7DCE2"], ["FC + ReLU", "128", "C9E2D3"], ["FC (logits)", "10", "E8B4B4"]];
  blocks.forEach(([h, sh, col], i) => {
    const x = 0.6 + i * 1.53;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.85, w: 1.38, h: 1.5, fill: { color: col }, line: { color: col }, rectRadius: 0.08 });
    T(s, h, { x: x + 0.05, y: 1.9, w: 1.28, h: 0.9, fontSize: 12.5, bold: true, align: "center", valign: "middle" });
    T(s, sh, { x: x + 0.05, y: 2.8, w: 1.28, h: 0.45, fontSize: 13, color: INK, align: "center" });
    if (i < blocks.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.39, y: 2.48, w: 0.13, h: 0.24, fill: { color: GREY }, line: { color: GREY } });
  });
  table(s, [
    ["Layer", "Output shape", "Parameters", "Share"],
    ["conv1: Conv2d(1, 32, 3, padding=1)", "32 × 28 × 28", "320", "0.1%"],
    ["conv2: Conv2d(32, 64, 3, padding=1)", "64 × 14 × 14", "18,496", "4.4%"],
    ["fc1: Linear(3136, 128)", "128", "401,536", "95.2%"],
    ["fc2: Linear(128, 10)", "10", "1,290", "0.3%"],
    ["Total", "", "421,642", "100%"],
  ], 0.6, 3.75, 7.9, [3.6, 1.6, 1.5, 1.2], { fs: 13.5, rowH: 0.4 });
  bullets(s, [
    "The two conv layers extract features with under 19K parameters; the first fully connected layer holds 95% of all weights.",
    "Loss: CrossEntropyLoss on the logits; optimizer: Adam, lr 0.001 (Week 2).",
    "Same train loop as the MLP notebook: only the model changed.",
  ], 8.8, 3.8, 3.95, 3.0, 14);
  s.addNotes("Here is the network in this week's notebook. A 28 by 28 grayscale image goes through a three-by-three convolution with 32 filters and padding one, ReLU, and max pooling to 14 by 14. Then 64 filters and pooling to seven by seven. We flatten the 64 maps into 3,136 numbers, then a fully connected layer of 128 and the output of 10 classes. Notice that the convolutions have under 19 thousand parameters, while the first fully connected layer holds 95 percent of all weights.");
}
{
  const s = content("MLP vs. CNN on images", "Same training loop, very different assumptions about the input");
  table(s, [
    ["", "MLP (Week 2)", "CNN (Week 3)"],
    ["Input", "Flattened vector: spatial layout lost", "Image tensor C × H × W: layout kept"],
    ["Connections", "Every input to every neuron", "Each neuron sees a small patch"],
    ["Weights", "Unique for every connection", "One small filter shared across positions"],
    ["Parameters (224×224×3, first layer)", "~150 million", "1,792 (64 filters 3×3)"],
    ["Shifted object", "Looks like a new input", "Same filter fires at the new position"],
    ["Features", "Learned, but no spatial prior", "Hierarchy: edges → parts → objects"],
    ["Best for", "Tabular data, small fixed inputs", "Images, video, spectrograms, any grid data"],
  ], 0.6, 1.8, 12.1, [3.4, 4.35, 4.35], { fs: 15, rowH: 0.52 });
  s.addNotes("To summarize the comparison: the MLP flattens the image and connects everything to everything, with a unique weight per connection. The CNN keeps the image layout, connects each neuron to a small patch, and shares filters across positions. The result is thousands instead of millions of parameters and built-in tolerance to where an object appears.");
}
{
  const s = content("Key takeaways", null);
  const k = [
    ["Vision is numbers", "A grayscale image is an H×W matrix; colour adds a channel dimension: H×W×3."],
    ["Convolution = slide, multiply, sum", "A small kernel detects one pattern everywhere. Hand-made filters find edges."],
    ["Filters are learned", "dL/dK = X ⋆ dL/dY;  dL/dX = full conv with rot180 K. Random kernels become edge detectors."],
    ["Padding and stride", "Output = ⌊(n + 2p − k)/s⌋ + 1. Padding keeps size and borders; stride downsamples."],
    ["RGB", "Kernels are as deep as the input; one kernel → one map; parameters = (k²·C_in + 1)·C_out."],
    ["From the brain to LeNet to AlexNet", "Local receptive fields, shared weights and hierarchy beat the MLP on images."],
  ];
  k.forEach(([h, b], i) => {
    const col = i % 2, r = Math.floor(i / 2), x = 0.6 + col * 6.15, y = 1.4 + r * 1.8;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.95, h: 1.6, fill: { color: LIGHT }, line: { color: LIGHT }, rectRadius: 0.08 });
    badge(s, x + 0.2, y + 0.2, i + 1, i % 2 ? TEAL : AMBER, 0.5);
    T(s, h, { x: x + 0.85, y: y + 0.2, w: 4.9, h: 0.45, fontSize: 17.5, bold: true });
    T(s, b, { x: x + 0.85, y: y + 0.7, w: 4.9, h: 0.8, fontSize: 14 });
  });
  s.addNotes("Six things to remember. Images are just numbers. Convolution slides a small kernel, multiplies and sums. The kernel values are weights learned by backpropagation with two simple formulas. Padding and stride control the output size through one formula. For colour, kernels are as deep as the input. And the whole design traces back to the visual cortex, through LeNet to AlexNet.");
}
{
  const s = content("In the notebook this week", "CNN_Code.ipynb: train the CNN on FashionMNIST and compare it with last week's MLP");
  const ex = [
    ["Run it as is", "Train for 5 epochs; record validation and test accuracy, and the parameter count."],
    ["Compare with the MLP", "Same data, same loop, same optimizer: what changes in accuracy and number of weights?"],
    ["Padding and stride", "Set padding=0, or stride=2 in conv1. Recompute the shapes with the formula and fix the Linear layer."],
    ["Filters and depth", "Try 16 or 64 filters, or a 5×5 kernel. How do parameters and accuracy change?"],
    ["Look inside", "Plot the 32 learned 3×3 kernels of conv1 and the feature maps for one image. Any edge detectors?"],
  ];
  ex.forEach(([h, b], i) => {
    const y = 1.8 + i * 0.98;
    badge(s, 0.6, y + 0.08, i + 1, i % 2 ? TEAL : AMBER, 0.5);
    T(s, h, { x: 1.35, y, w: 3.2, h: 0.6, fontSize: 17, bold: true, valign: "middle" });
    T(s, b, { x: 4.6, y, w: 8.1, h: 0.7, fontSize: 15, valign: "middle" });
  });
  s.addNotes("In the notebook this week you will train the CNN on FashionMNIST. Run it as is, then compare it against last week's MLP on the same data. Then experiment: change the padding or stride and use the output-size formula to fix the shapes. Change the number of filters or the kernel size. And finally, plot the learned first-layer kernels and the feature maps for one image, and look for edge detectors like the ones we built by hand today.");
}
{
  const s = content("References", null);
  bullets(s, [
    "Hubel, D. H. and Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat's visual cortex. Journal of Physiology, 160, 106–154.",
    "Fukushima, K. (1980). Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. Biological Cybernetics, 36, 193–202.",
    "LeCun, Y. et al. (1989). Backpropagation applied to handwritten zip code recognition. Neural Computation, 1(4), 541–551.",
    "LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11).",
    "Deng, J. et al. (2009). ImageNet: a large-scale hierarchical image database. CVPR.",
    "Krizhevsky, A., Sutskever, I. and Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. NeurIPS.",
    "He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep residual learning for image recognition. CVPR.",
    "Dumoulin, V. and Visin, F. (2016). A guide to convolution arithmetic for deep learning. arXiv:1603.07285.",
    "Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning, Chapter 9: Convolutional Networks. MIT Press.",
  ], 0.6, 1.3, 12.1, 5.6, 13.5);
  s.addNotes("These are the key papers if you want to go deeper: Hubel and Wiesel's original work, Fukushima's Neocognitron, LeCun's papers from 1989 and 1998, ImageNet, AlexNet, ResNet, and an excellent guide to convolution arithmetic for padding and stride.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
