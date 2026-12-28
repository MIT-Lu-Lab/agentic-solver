// Without JavaScript the section links stay visible at every width.
const sections = document.querySelector(".site nav");
if (sections) {
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "nav-toggle";
  toggle.textContent = "Menu";
  sections.id = "homepage-sections";
  toggle.setAttribute("aria-controls", sections.id);
  toggle.setAttribute("aria-expanded", "false");
  sections.before(toggle);
  toggle.addEventListener("click", () => {
    toggle.setAttribute("aria-expanded", toggle.getAttribute("aria-expanded") === "false");
  });
  sections.addEventListener("click", () => toggle.setAttribute("aria-expanded", "false"));
  sections.parentElement.addEventListener("keydown", event => {
    if (event.key === "Escape" && toggle.getAttribute("aria-expanded") === "true") {
      toggle.setAttribute("aria-expanded", "false");
      toggle.focus();
    }
  });
}

// Every live figure gets a run() that starts it from the beginning. It starts when it is first seen.
// The markup already shows the final numbers, so the pages also read well without this script.
const seen = new IntersectionObserver(entries => entries.filter(e => e.isIntersecting).forEach(e => { seen.unobserve(e.target); e.target.run(); }), { threshold: .4 });

// The treatment of a made-up patient, drawn in centimeters around the point that the machine turns around. The strengths of
// the beam come from art/cancer_plan.py, and the dose is computed here with the same formula. A dot covers as much of its
// place as the dose there is of the prescribed one. Returns a function that draws the state after a part of the turn (0 to 1).
function treatment(scene) {
  const { body: [a, b], center: [cx, cy], strips, width, weaker, blur, unit } = JSON.parse(scene.dataset.plan);
  const canvas = scene.querySelector("canvas"), g = canvas.getContext("2d"), n = strips.length, half = strips[0].length / 2, ring = 21.5;
  const edge = u => 1 / (1 + Math.exp(-u / blur)), most = Math.max(...strips.flat());
  const across = strips.map(row => Float32Array.from({ length: 322 }, (_, i) => unit * row.reduce((sum, w, k) => {
    const u = i / 20 - 8 - width * (k + .5 - half);
    return w && Math.abs(u) < 2 ? sum + w * (edge(u + width / 2) - edge(u - width / 2)) : sum;
  }, 0)));
  let scale = 0, size = 0, points = [], dose, next, done, last;

  function resize() {
    const css = canvas.clientWidth, dots = devicePixelRatio || 1;
    if (!css || size === css * dots) return css > 0;
    size = canvas.width = canvas.height = css * dots;
    scale = size / (2 * 23.5);
    const step = Math.max(4.4, css / 88) * dots / scale;
    points = [];
    for (let y = -Math.floor(b / step) * step; y < b; y += step)
      for (let x = -Math.floor(a / step) * step; x < a; x += step) if ((x / a) ** 2 + (y / b) ** 2 < .975) points.push([x, y]);
    points.step = step;
    done = last = -1;
    return true;
  }

  const beam = k => points.map(([x, y]) => {
    const t = 2 * Math.PI * k / n, s = Math.sin(t), c = Math.cos(t), vx = -s / a, vy = c / b, mx = x / a, my = y / b;
    const mv = mx * vx + my * vy, vv = vx * vx + vy * vy, depth = (mv + Math.sqrt(mv * mv + vv * (1 - mx * mx - my * my))) / vv;
    const i = 20 * ((x - cx) * c + (y - cy) * s + 8), j = Math.floor(i);
    return j < 0 || j > 320 ? 0 : Math.exp(-weaker * depth) * (across[k][j] + (across[k][j + 1] - across[k][j]) * (i - j));
  });

  return turn => {
    if (!resize()) return;
    const at = Math.min(Math.max(turn, 0), 1) * n, k = Math.min(Math.floor(at), n - 1), on = turn > 0 && turn < 1;
    if (at === last) return;
    last = at;
    if (done < 0 || k < done) { dose = points.map(() => 0); done = 0; next = beam(0); }
    while (done < k) { dose = dose.map((d, i) => d + next[i]); next = beam(++done); }
    g.setTransform(scale, 0, 0, scale, size / 2, size / 2);
    g.clearRect(-ring * 2, -ring * 2, ring * 4, ring * 4);

    const row = strips[k], open = row.map((w, i) => w > most / 30 ? i : -1).filter(i => i >= 0), side = i => width * (i - half);
    g.save();
    g.rotate(2 * Math.PI * at / n);
    if (on) {
      const light = g.createLinearGradient(0, -ring, 0, 16);
      light.addColorStop(0, "#fff"); light.addColorStop(1, "#fff0");
      g.fillStyle = light;
      for (const i of open) { g.globalAlpha = .2 + .8 * row[i] / most; g.fillRect(side(i), -ring, width + .02, ring + 16); }
      g.globalAlpha = 1;
    }
    g.fillStyle = "#141414";
    const [l, r] = on && open.length ? [side(open[0]), side(open.at(-1) + 1)] : [0, 0];
    g.fillRect(-4, -ring - 1.4, 8, 2.4);
    g.fillRect(-7, -ring + 1.5, l + 7, 1);
    g.fillRect(r, -ring + 1.5, 7 - r, 1);
    g.restore();

    g.translate(-cx, -cy);
    g.fillStyle = "#141414";
    g.beginPath();
    points.forEach(([x, y], i) => {
      const r = .564 * points.step * Math.sqrt(dose[i] + (at - k) * next[i]);
      if (r * scale > .3) { g.moveTo(x + r, y); g.arc(x, y, r, 0, 7); }
    });
    g.fill();
  };
}

// Both solvers start together. Each bar grows in real time until its solver is done; both have the same scale.
for (const box of document.querySelectorAll(".race")) {
  const data = JSON.parse(box.dataset.race), form = box.querySelector("form"), part = name => box.querySelector("." + name);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches, turn = box.querySelector("canvas") && treatment(part("scene"));
  const put = (name, text) => { if (part(name).textContent !== text) part(name).textContent = text; };
  let race = data[0], frame = 0;

  function show(t) {
    for (const who of ["ours", "base"]) {
      const clock = race[who] < 120 ? t.toFixed(1) + " s" : Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
      put(who + " output", t < race[who] ? clock : race[who + "Text"]);
      part(who + " i").style.setProperty("--x", Math.min(t, race[who]) / race.base);
    }
    box.classList.toggle("running", t < race.ours);
    if (part("left")) {
      const left = Math.ceil(race.base - t), minutes = Math.floor(left / 60);
      put("left", t < race.ours || left <= 0 ? "" : `${part("base b").textContent} needs another ${minutes ? minutes + " min " : ""}${left % 60} s.`);
    }
    if (turn) turn((t - race.ours) / 9);
    return t >= race.base + (turn ? 9 : 0);
  }

  function run() {
    cancelAnimationFrame(frame);
    race = data[form.elements.race.value];
    for (const picture of box.parentElement.querySelectorAll("[data-case]")) picture.toggleAttribute("hidden", picture.dataset.case !== form.elements.race.value);
    for (const name of ["speedup", "scaled", "rival"]) if (part(name)) part(name).textContent = race[name];
    part("base b").textContent = race.rival;
    if (still) return show(race.base + 9);
    const start = performance.now();
    const tick = now => { if (!show(Math.max(0, now - start) / 1000)) frame = requestAnimationFrame(tick); };
    frame = requestAnimationFrame(tick);
  }

  form.addEventListener("submit", e => e.preventDefault());
  form.addEventListener("change", run);
  form.querySelector("button").addEventListener("click", run);
  form.querySelector("button").hidden = still;
  if (turn) turn(1);
  box.run = run;
}

// Pairs of bars with a switch above them.
// A small grid with two plans. A click on a line lets it fail, and the others show what they carry then.
for (const box of document.querySelectorAll(".outage")) {
  const plans = JSON.parse(box.dataset.plans), form = box.querySelector("form"), wires = [...box.querySelectorAll(".wire")], plants = box.querySelectorAll(".plant"), cities = box.querySelectorAll(".uses");
  let out = 0;
  const show = () => {
    // Challenge 1: one plan for all failures. Challenge 2: plants and cities can change after each of them
    const plan = plans[form.elements.plan.value], now = plan.states ? plan.states[out + 1] : plan, loads = plan.states ? now.loads : plan.loads[out + 1], most = Math.max(...loads);
    wires.forEach((wire, k) => {
      wire.classList.toggle("out", k === out);
      wire.classList.toggle("over", loads[k] > 100);
      wire.style.setProperty("--w", loads[k] / 100);
      wire.querySelector("text").textContent = k === out ? "fails" : loads[k] + "%";
    });
    plants.forEach((text, k) => { text.textContent = now.plants[k]; });
    cities.forEach((city, k) => {
      city.classList.toggle("less", now.cities[k] < city.dataset.full);
      city.style.setProperty("--full", now.cities[k] / city.dataset.full);
      city.querySelector("text").textContent = now.cities[k];
    });
    box.querySelector("p b").textContent = plan.cost;
    box.querySelector("p span").textContent = now.say ? now.say : out < 0 ? "No line fails, and none is over its limit."
      : most > 100 ? `One line fails, and another one has to carry ${most}% of its limit.` : "One line fails, and all others stay within their limits.";
  };
  const fail = k => { out = k; show(); };
  wires.forEach((wire, k) => {
    wire.addEventListener("click", () => fail(out === k ? -1 : k));
    wire.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fail(out === k ? -1 : k); } });
  });
  form.addEventListener("submit", e => e.preventDefault());
  form.addEventListener("change", show);
  form.querySelector("button").addEventListener("click", () => fail(out + 1 < wires.length ? out + 1 : 0));
}

for (const box of document.querySelectorAll(".switched")) {
  const sets = JSON.parse(box.dataset.sets), form = box.querySelector("form"), rows = [...box.querySelectorAll(".pair")];
  form.addEventListener("submit", e => e.preventDefault());
  form.addEventListener("change", () => sets[form.elements.w.value].forEach((pair, i) =>
    rows[i].querySelectorAll(".track").forEach((track, j) => {
      track.querySelector("i").style.setProperty("--x", pair[j][0]);
      track.querySelector("output").textContent = pair[j][1];
    })));
}

// The recorded rocket landing: the path flown so far, and the current plan as dots. The data has a state every 0.1 s and
// a plan every 0.3 s; in between they are interpolated.
for (const box of document.querySelectorAll(".flight")) {
  const sets = JSON.parse(box.dataset.sets), form = box.querySelector("form"), button = form.querySelector("button");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches, part = name => box.querySelector("." + name);
  let set, frame = 0;

  function at(list, k) {
    const i = Math.min(Math.floor(k), list.length - 2);
    return list[i].map((v, j) => v + (list[i + 1][j] - v) * (k - i));
  }

  function show(t) {
    const last = set.path.length - 1, k = Math.min(t / 0.1, last), [x, y, tilt, thrust] = at(set.path, k);
    part("flown").setAttribute("points", [...set.path.slice(0, Math.floor(k) + 1).map(p => p.slice(0, 2)), [x, y]].join(" "));
    part("plan").setAttribute("points", [x, y, ...at(set.plan, k / 3).slice(2)].join());
    part("rocket").setAttribute("transform", `translate(${x},${y}) rotate(${tilt})`);
    part("flame").setAttribute("transform", `translate(0 22) scale(1 ${thrust})`);
    part("count").textContent = Math.round(2 * k) + 1;
    return k === last;
  }

  function run() {
    cancelAnimationFrame(frame);
    set = sets[form.elements.n.value];
    for (const name of ["rival", "base", "ours", "speedup"]) part(name).textContent = set[name];
    part("share").style.width = 100 * set.share + "%";
    if (still) return show(2.4);
    const start = performance.now();
    const tick = now => { if (!show(Math.max(0, now - start) / 1000)) frame = requestAnimationFrame(tick); };
    frame = requestAnimationFrame(tick);
  }

  form.addEventListener("submit", e => e.preventDefault());
  form.addEventListener("change", run);
  button.addEventListener("click", run);
  button.hidden = still;
  box.run = run;
}

for (const box of document.querySelectorAll(".race, .flight")) seen.observe(box);

// Copies the BibTeX entry. If the browser does not allow it, the entry is selected instead.
document.querySelectorAll(".bibtex").forEach(box => {
  const button = box.querySelector("button"), entry = box.querySelector("pre"), label = button.textContent;
  button.hidden = false;
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(entry.textContent);
      button.textContent = "Copied";
    } catch {
      getSelection().selectAllChildren(entry);
      button.textContent = "Selected, now copy it";
    }
    setTimeout(() => button.textContent = label, 2500);
  };
});
