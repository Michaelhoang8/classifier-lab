const $ = (id) => document.getElementById(id);
const COLORS = [
  "#e19dbc",
  "#e7bd75",
  "#8dc6bb",
  "#b0a4ef",
  "#ed9c8f",
  "#b5ce86",
  "#c9ab94",
];
const pct = (value) => `${(value * 100).toFixed(1)}%`;
const number = (value, digits = 4) =>
  Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });
const pretty = (value) =>
  value === "AspectRation"
    ? "Aspect ratio"
    : value.replace(/([a-z])([A-Z])/g, "$1 $2");
const cultivar = (value) => value[0] + value.slice(1).toLowerCase();
let study,
  selected,
  activeView = "matrix",
  filter = {},
  offset = 0,
  recordsRevision = 0,
  specimenRevision = 0,
  plotRevision = 0,
  plot = null,
  drawn = [];
function node(tag, text, className) {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = text;
  if (className) result.className = className;
  return result;
}
function svg(tag, attrs, text) {
  const result = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs))
    result.setAttribute(key, value);
  if (text !== undefined) result.textContent = text;
  return result;
}
async function request(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Request failed");
  return result;
}
function status(message) {
  $("status").textContent = message;
}
function updateHeading() {
  if (!study) return;
  if (activeView === "measurements") {
    const split = $("plot-split").value;
    const count = Object.values(study.source.split_counts[split]).reduce(
      (a, b) => a + b,
      0,
    );
    $("view-split-label").textContent =
      `${split === "train" ? "TRAINING" : split.toUpperCase()} SPLIT`;
    $("test-summary").textContent =
      `${count.toLocaleString()} plotted specimens · ${pretty($("x-axis").value)} / ${pretty($("y-axis").value)}`;
  } else {
    const metrics = study.test_metrics.logistic_calibrated;
    $("view-split-label").textContent = "FROZEN TEST SPLIT";
    $("test-summary").textContent =
      `${metrics.rows.toLocaleString()} held-out specimens · ${pct(metrics.accuracy)} accuracy · F1 ${metrics.macro_f1.toFixed(3)}`;
  }
}
function activate(element, action) {
  element.addEventListener("click", action);
  element.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      action();
    }
  });
}

function matrix() {
  const cells = [node("span")],
    values = study.test_metrics.logistic_calibrated.confusion;
  study.classes.forEach((label) =>
    cells.push(node("span", label, "matrix-label")),
  );
  values.forEach((row, i) => {
    cells.push(node("span", study.classes[i], "matrix-label row"));
    const total = row.reduce((a, b) => a + b, 0);
    row.forEach((count, j) => {
      const cell = node("button", String(count), "matrix-cell");
      const strength = count / total;
      cell.style.backgroundColor =
        i === j
          ? `rgba(139,107,190,${0.16 + 0.54 * strength})`
          : `rgba(221,127,112,${count ? 0.11 + 0.4 * Math.sqrt(strength) : 0.025})`;
      if (i === j && strength > 0.4) cell.style.color = "#fff";
      cell.append(node("small", pct(strength)));
      cell.setAttribute(
        "aria-label",
        `${study.classes[i]} predicted ${study.classes[j]}: ${count} specimens`,
      );
      cell.setAttribute(
        "aria-pressed",
        String(
          filter.truth === study.classes[i] &&
            filter.prediction === study.classes[j],
        ),
      );
      cell.onclick = () => {
        filter = { truth: study.classes[i], prediction: study.classes[j] };
        offset = 0;
        $("errors-only").checked = false;
        matrix();
        loadRecords(true);
      };
      cells.push(cell);
    });
  });
  $("matrix").replaceChildren(...cells);
  $("matrix-note").textContent = filter.truth
    ? `${cultivar(filter.truth)} predicted ${cultivar(filter.prediction)}.`
    : "Select a cell to inspect its specimens.";
}

async function loadRecords(choose = false) {
  const ticket = ++recordsRevision;
  const selectionAtStart = specimenRevision;
  const viewAtStart = activeView;
  const params = new URLSearchParams({
    split: "test",
    offset: String(offset),
    limit: "15",
    ...filter,
  });
  if ($("errors-only").checked) params.set("errors", "true");
  try {
    const result = await request(`/api/study/records?${params}`);
    if (ticket !== recordsRevision) return;
    $("row-count").textContent = result.total.toLocaleString();
    $("page-info").textContent =
      `${result.total ? offset + 1 : 0}–${Math.min(offset + 15, result.total)} / ${result.total.toLocaleString()}`;
    $("previous").disabled = offset === 0;
    $("next").disabled = offset + 15 >= result.total;
    $("records").replaceChildren(
      ...result.items.map((item) => {
        const row = node("tr");
        row.tabIndex = 0;
        row.setAttribute("role", "button");
        row.setAttribute(
          "aria-label",
          `Inspect source row ${item.source_record}`,
        );
        row.setAttribute(
          "aria-selected",
          String(selected?.source_record === item.source_record),
        );
        for (const value of [
          `#${item.source_record}`,
          cultivar(item.truth),
          cultivar(item.prediction),
          pct(item.confidence),
          item.truth === item.prediction ? "Correct" : "Error",
        ])
          row.append(node("td", value));
        if (item.truth !== item.prediction) row.lastChild.className = "wrong";
        activate(row, () => loadSpecimen(item.source_record));
        return row;
      }),
    );
    if (!result.items.length) {
      const row = node("tr");
      const cell = node("td", "No specimens in this selection.", "empty");
      cell.colSpan = 5;
      row.append(cell);
      $("records").append(row);
    }
    if (
      choose &&
      result.items.length &&
      specimenRevision === selectionAtStart &&
      activeView === viewAtStart
    )
      await loadSpecimen(result.items[0].source_record);
  } catch (error) {
    if (ticket === recordsRevision) status(error.message);
  }
}

async function loadSpecimen(id) {
  const ticket = ++specimenRevision;
  try {
    const result = await request(`/api/study/specimen/${id}`);
    if (ticket !== specimenRevision) return;
    selected = result;
    renderSpecimen();
    document
      .querySelectorAll("#records tr[role=button]")
      .forEach((row) =>
        row.setAttribute(
          "aria-selected",
          String(row.getAttribute("aria-label") === `Inspect source row ${id}`),
        ),
      );
    status(
      `Source row ${id} · ${result.split} split · ${result.source_records.length} original row${result.source_records.length === 1 ? "" : "s"} in numeric group`,
    );
  } catch (error) {
    if (ticket === specimenRevision) status(error.message);
  }
}

function renderSpecimen() {
  $("specimen-record").textContent = `SOURCE ROW ${selected.source_record}`;
  $("specimen-split").textContent = selected.split.toUpperCase();
  $("specimen-name").textContent = cultivar(selected.truth);
  const major = selected.x[2],
    minor = selected.x[3],
    scale = 190 / major;
  const canvas = $("specimen-shape");
  canvas.replaceChildren();
  canvas.append(
    svg("line", {
      x1: 40,
      y1: 130,
      x2: 300,
      y2: 130,
      stroke: "#44364e",
      "stroke-dasharray": "3 5",
    }),
    svg("line", {
      x1: 170,
      y1: 25,
      x2: 170,
      y2: 235,
      stroke: "#44364e",
      "stroke-dasharray": "3 5",
    }),
  );
  canvas.append(
    svg("ellipse", {
      cx: 170,
      cy: 130,
      rx: (minor * scale) / 2,
      ry: 95,
      fill: COLORS[study.classes.indexOf(selected.truth)],
      "fill-opacity": 0.2,
      stroke: COLORS[study.classes.indexOf(selected.truth)],
      "stroke-width": 1.5,
    }),
  );
  canvas.append(
    svg("ellipse", {
      cx: 170,
      cy: 130,
      rx: (minor * scale) / 2 - 5,
      ry: 90,
      fill: "none",
      stroke: COLORS[study.classes.indexOf(selected.truth)],
      "stroke-opacity": 0.2,
      "stroke-width": 0.6,
    }),
  );
  canvas.append(
    svg("line", {
      x1: 170,
      y1: 35,
      x2: 170,
      y2: 225,
      stroke: "#c8a7ee",
      "stroke-width": 0.8,
    }),
    svg("line", {
      x1: 170 - (minor * scale) / 2,
      y1: 130,
      x2: 170 + (minor * scale) / 2,
      y2: 130,
      stroke: "#c8a7ee",
      "stroke-width": 0.8,
    }),
  );
  canvas.append(
    svg(
      "text",
      {
        x: 170,
        y: 252,
        "text-anchor": "middle",
        fill: "#b2a7bc",
        "font-size": 12,
        "font-family": "JetBrains Mono,monospace",
      },
      `Major ${number(major, 2)} / minor ${number(minor, 2)}`,
    ),
  );
  const result = node(
    "div",
    undefined,
    "result-line" + (selected.truth !== selected.prediction ? " error" : ""),
  );
  result.append(
    node("strong", `Prediction: ${cultivar(selected.prediction)}`),
    node("br"),
    node(
      "span",
      `${pct(selected.confidence)} confidence · ${selected.truth === selected.prediction ? "Matches reference" : "Does not match reference"}`,
    ),
  );
  $("specimen-result").replaceChildren(result);
  $("probabilities").replaceChildren(
    ...study.classes.map((label, index) => {
      const row = node("div", undefined, "probability"),
        track = node("span", undefined, "probability-track"),
        fill = node("span", undefined, "probability-fill");
      fill.style.display = "block";
      fill.style.width = `${100 * selected.probabilities[index]}%`;
      track.append(fill);
      row.append(
        node("span", cultivar(label)),
        track,
        node("span", pct(selected.probabilities[index])),
      );
      return row;
    }),
  );
  const explanation = selected.explanation;
  $("contributions").replaceChildren(
    ...[...explanation.contributions]
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .map((item) => {
        const row = node("div", undefined, "contribution");
        row.append(
          node("span", pretty(item.feature)),
          node("span", `${item.value >= 0 ? "+" : ""}${item.value.toFixed(3)}`),
        );
        return row;
      }),
  );
  $("margin-check").textContent =
    `${cultivar(explanation.winner)} versus ${cultivar(explanation.runner_up)}: intercept ${explanation.intercept.toFixed(3)} + contributions = ${explanation.logit_margin.toFixed(3)} logit margin.`;
  $("neighbours").replaceChildren(
    ...selected.neighbours.map((item) => {
      const button = node("button", undefined, "neighbour");
      button.append(
        node("span", `#${item.source_record} · ${cultivar(item.truth)}`),
        node("span", item.distance.toFixed(3)),
      );
      button.onclick = () => loadSpecimen(item.source_record);
      return button;
    }),
  );
  $("measurements").replaceChildren(
    ...study.features.map((feature, index) => {
      const row = node("div");
      row.append(
        node("dt", pretty(feature)),
        node("dd", number(selected.x[index], 7)),
      );
      return row;
    }),
  );
  if (plot && activeView === "measurements") drawScatter();
}

function reliability() {
  const chart = $("reliability");
  chart.replaceChildren();
  const left = 60,
    right = 660,
    top = 25,
    bottom = 340;
  for (let tick = 0; tick <= 5; tick++) {
    const value = tick / 5,
      x = left + value * (right - left),
      y = bottom - value * (bottom - top);
    chart.append(
      svg("line", { x1: left, y1: y, x2: right, y2: y, stroke: "#39303f" }),
      svg(
        "text",
        {
          x: left - 12,
          y: y + 4,
          "text-anchor": "end",
          "font-size": 12,
          fill: "#b2a7bc",
        },
        pct(value),
      ),
      svg(
        "text",
        {
          x,
          y: bottom + 25,
          "text-anchor": "middle",
          "font-size": 12,
          fill: "#b2a7bc",
        },
        pct(value),
      ),
    );
  }
  chart.append(
    svg("line", {
      x1: left,
      y1: bottom,
      x2: right,
      y2: top,
      stroke: "#756581",
      "stroke-dasharray": "5 5",
    }),
  );
  [
    ["logistic_raw", "#efb58c"],
    ["logistic_calibrated", "#c8a7ee"],
  ].forEach(([name, color]) => {
    const bins = study.test_metrics[name].reliability_bins.filter(
      (bin) => bin.count,
    );
    chart.append(
      svg("polyline", {
        points: bins
          .map(
            (bin) =>
              `${left + bin.confidence * (right - left)},${bottom - bin.accuracy * (bottom - top)}`,
          )
          .join(" "),
        fill: "none",
        stroke: color,
        "stroke-width": 2,
      }),
    );
    bins.forEach((bin) => {
      const point = svg("circle", {
        cx: left + bin.confidence * (right - left),
        cy: bottom - bin.accuracy * (bottom - top),
        r: 3 + Math.sqrt(bin.count) / 5,
        fill: color,
        "fill-opacity": 0.65,
      });
      point.append(
        svg(
          "title",
          {},
          `${name}: ${bin.count} rows, confidence ${pct(bin.confidence)}, accuracy ${pct(bin.accuracy)}`,
        ),
      );
      chart.append(point);
    });
  });
  chart.append(
    svg(
      "text",
      { x: 80, y: 45, "font-size": 13, fill: "#efb58c" },
      "Raw logistic",
    ),
    svg(
      "text",
      { x: 80, y: 67, "font-size": 13, fill: "#c8a7ee" },
      "Temperature calibrated",
    ),
  );
  const difference =
    study.test_metrics.logistic_calibrated.log_loss -
    study.test_metrics.logistic_raw.log_loss;
  $("calibration-finding").textContent =
    `Temperature ${study.calibration.temperature.toFixed(3)}, fitted on calibration rows only. Held-out log loss ${difference > 0 ? "increased" : "decreased"} by ${Math.abs(difference).toFixed(5)}. ${difference > 0 ? "Calibration did not improve this test result." : "This result applies to the frozen test split."}`;
  const names = {
    training_prior: "Training prior",
    logistic_raw: "Logistic / raw",
    logistic_calibrated: "Logistic / calibrated",
    random_forest: "Random forest",
  };
  $("model-metrics").replaceChildren(
    ...Object.entries(study.test_metrics).map(([name, metrics]) => {
      const row = node("tr");
      [
        names[name],
        pct(metrics.accuracy),
        metrics.macro_f1.toFixed(4),
        metrics.log_loss.toFixed(4),
        metrics.brier.toFixed(4),
        metrics.ece.toFixed(4),
      ].forEach((value) => row.append(node("td", value)));
      return row;
    }),
  );
  $("risk-table").replaceChildren(
    ...study.test_metrics.logistic_calibrated.risk_coverage.map((item) => {
      const row = node("tr");
      [
        pct(item.threshold),
        item.retained,
        pct(item.coverage),
        item.errors,
        item.risk === null ? "—" : pct(item.risk),
      ].forEach((value) => row.append(node("td", value)));
      return row;
    }),
  );
}

function method() {
  const entries = Object.entries(study.source.split_counts);
  $("split-strip").replaceChildren(
    ...entries.map(([split, classes]) => {
      const count = Object.values(classes).reduce((a, b) => a + b, 0),
        part = node("div", split);
      part.style.flexGrow = count;
      part.style.flexBasis = "0";
      part.append(node("strong", count.toLocaleString()));
      return part;
    }),
  );
  const fields = [
    [
      "Source",
      `${study.source.source_rows.toLocaleString()} measured rows; ${study.source.unique_feature_groups.toLocaleString()} exact numeric-feature groups.`,
    ],
    [
      "Duplicates",
      `${study.source.duplicate_rows_excluded} repeated rows excluded. Earliest source row represents each group. Conflicting labels would fail validation.`,
    ],
    [
      "Fit",
      `Training-only mean and scale. C=${study.selection.selected_C} selected by tuning log loss. Scalar temperature fitted on the separate calibration split.`,
    ],
    [
      "Test interval",
      `Accuracy ${study.uncertainty.accuracy.map(pct).join("–")}; macro F1 ${study.uncertainty.macro_f1.map((value) => value.toFixed(3)).join("–")}. 300 stratified bootstrap resamples; conditional on this corpus.`,
    ],
    ["Split SHA-256", study.source.split_sha256],
  ];
  $("method-fields").replaceChildren(
    ...fields.map(([key, value]) => {
      const row = node("div");
      row.append(node("dt", key), node("dd", value));
      return row;
    }),
  );
  $("cohorts").replaceChildren(
    ...study.cohorts.map((item) => {
      const row = node("tr");
      [
        pretty(item.feature),
        item.quartile,
        item.count,
        pct(item.accuracy),
        item.log_loss.toFixed(4),
      ].forEach((value) => row.append(node("td", value)));
      return row;
    }),
  );
}

async function loadPlot() {
  const ticket = ++plotRevision;
  updateHeading();
  plot = null;
  drawn = [];
  const canvas = $("scatter");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  try {
    const result = await request(
      `/api/study/plot?${new URLSearchParams({ split: $("plot-split").value, x: $("x-axis").value, y: $("y-axis").value })}`,
    );
    if (ticket !== plotRevision) return;
    plot = result;
    drawScatter();
  } catch (error) {
    if (ticket === plotRevision) status(error.message);
  }
}
function drawScatter() {
  if (!plot || activeView !== "measurements") return;
  const canvas = $("scatter"),
    box = canvas.getBoundingClientRect(),
    ratio = devicePixelRatio || 1;
  if (box.width < 1) return;
  canvas.width = Math.round(box.width * ratio);
  canvas.height = Math.round(box.height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.clearRect(0, 0, box.width, box.height);
  const left = 62,
    right = box.width - 18,
    top = 20,
    bottom = box.height - 50;
  const xs = plot.points.map((p) => p[1]),
    ys = plot.points.map((p) => p[2]),
    xmin = Math.min(...xs),
    xmax = Math.max(...xs),
    ymin = Math.min(...ys),
    ymax = Math.max(...ys);
  const xx = (x) => left + ((x - xmin) / (xmax - xmin || 1)) * (right - left),
    yy = (y) => bottom - ((y - ymin) / (ymax - ymin || 1)) * (bottom - top);
  ctx.font = '12px "JetBrains Mono",monospace';
  ctx.lineWidth = 1;
  for (let tick = 0; tick <= 4; tick++) {
    const f = tick / 4,
      x = left + f * (right - left),
      y = bottom - f * (bottom - top);
    ctx.strokeStyle = "#39303f";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillStyle = "#b2a7bc";
    ctx.textAlign = "right";
    ctx.fillText(number(ymin + f * (ymax - ymin), 2), left - 10, y + 4);
    ctx.textAlign = "center";
    ctx.fillText(number(xmin + f * (xmax - xmin), 1), x, bottom + 23);
  }
  drawn = plot.points.map((point) => ({
    point,
    x: xx(point[1]),
    y: yy(point[2]),
  }));
  for (const item of drawn) {
    ctx.beginPath();
    ctx.arc(
      item.x,
      item.y,
      selected?.source_record === item.point[0] ? 6 : 2.7,
      0,
      Math.PI * 2,
    );
    ctx.fillStyle = COLORS[item.point[3]];
    ctx.globalAlpha = 0.6;
    ctx.fill();
    ctx.globalAlpha = 1;
    if (!item.point[4] || selected?.source_record === item.point[0]) {
      ctx.strokeStyle =
        selected?.source_record === item.point[0] ? "#f6ecff" : "#f7a88f";
      ctx.lineWidth = 1.3;
      ctx.stroke();
    }
  }
  ctx.fillStyle = "#b2a7bc";
  ctx.textAlign = "center";
  ctx.fillText(pretty(plot.x), (left + right) / 2, box.height - 4);
}
$("scatter").onclick = (event) => {
  const box = event.currentTarget.getBoundingClientRect(),
    x = event.clientX - box.left,
    y = event.clientY - box.top;
  const nearest = drawn
    .map((item) => ({ ...item, d: (item.x - x) ** 2 + (item.y - y) ** 2 }))
    .sort((a, b) => a.d - b.d)[0];
  if (nearest && nearest.d < 150) loadSpecimen(nearest.point[0]);
};
new ResizeObserver(() => drawScatter()).observe($("scatter"));

document.querySelectorAll("[data-view]").forEach(
  (button) =>
    (button.onclick = () => {
      activeView = button.dataset.view;
      document
        .querySelectorAll("[data-view]")
        .forEach((item) =>
          item.setAttribute("aria-pressed", String(item === button)),
        );
      for (const view of ["matrix", "measurements", "reliability", "method"])
        $(view + "-view").hidden = view !== activeView;
      $("view-title").textContent = {
        matrix: "Observed classification",
        measurements: "Measured shape",
        reliability: "Confidence and error",
        method: "Model qualification",
      }[activeView];
      updateHeading();
      if (activeView === "measurements") loadPlot();
    }),
);
for (const name of ["x-axis", "y-axis", "plot-split"])
  $(name).onchange = loadPlot;
$("errors-only").onchange = () => {
  offset = 0;
  loadRecords(true);
};
$("clear-cell").onclick = () => {
  filter = {};
  offset = 0;
  matrix();
  loadRecords(true);
};
$("previous").onclick = () => {
  offset = Math.max(0, offset - 15);
  loadRecords();
};
$("next").onclick = () => {
  offset += 15;
  loadRecords();
};
$("try-values").onclick = () => {
  if (!selected) return;
  editRevision++;
  $("edited-result").replaceChildren();
  $("edit-fields").replaceChildren(
    ...study.features.map((feature, index) => {
      const label = node("label", pretty(feature)),
        input = node("input");
      input.type = "number";
      input.step = "any";
      input.min = "0.000000000001";
      input.max = "100000000";
      input.required = true;
      input.value = selected.x[index];
      input.name = feature;
      label.append(input);
      return label;
    }),
  );
  $("edit-dialog").showModal();
};
$("close-edit").onclick = () => $("edit-dialog").close();
$("edit-dialog").addEventListener("close", () => editRevision++);
let editRevision = 0;
$("edit-fields").oninput = () => {
  editRevision++;
  $("edited-result").textContent = "";
};
$("edit-form").onsubmit = async (event) => {
  event.preventDefault();
  const ticket = ++editRevision;
  const values = study.features.map((feature) =>
    Number(event.currentTarget.elements.namedItem(feature).value),
  );
  try {
    const result = await request("/api/study/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Portfolio-Client": "browser",
      },
      body: JSON.stringify({ features: values }),
    });
    if (ticket !== editRevision) return;
    $("edited-result").textContent =
      `Hypothetical prediction: ${cultivar(result.prediction)} / ${pct(result.confidence)} confidence.${result.outside_train_range.length ? " Outside training range: " + result.outside_train_range.map(pretty).join(", ") + "." : ""}`;
  } catch (error) {
    if (ticket === editRevision) $("edited-result").textContent = error.message;
  }
};

try {
  study = await request("/api/study");
  const metrics = study.test_metrics.logistic_calibrated;
  $("test-summary").textContent =
    `${metrics.rows.toLocaleString()} held-out specimens · ${pct(metrics.accuracy)} accuracy · F1 ${metrics.macro_f1.toFixed(3)}`;
  $("source-digest").textContent =
    `Source SHA-256 ${study.manifest.source_sha256.slice(0, 16)}…`;
  for (const id of ["x-axis", "y-axis"])
    $(id).replaceChildren(
      ...study.features.map((feature) => {
        const option = node("option", pretty(feature));
        option.value = feature;
        return option;
      }),
    );
  $("y-axis").value = "AspectRation";
  $("scatter-legend").replaceChildren(
    ...study.classes.map((label, index) => {
      const item = node("span"),
        mark = node("i");
      mark.style.backgroundColor = COLORS[index];
      item.append(mark, node("span", cultivar(label)));
      return item;
    }),
  );
  matrix();
  reliability();
  method();
  await loadRecords(true);
  document.body.dataset.ready = "true";
} catch (error) {
  status(`Study unavailable: ${error.message}`);
  document.body.dataset.ready = "false";
}
