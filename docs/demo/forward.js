// Deterministic CPU demonstration for a synthetic B=H=1 fixture.
function bf16Rows(encoded, width) {
  const bytes = Uint8Array.from(atob(encoded), (letter) =>
    letter.charCodeAt(0),
  );
  const view = new DataView(bytes.buffer);
  const scratch = new DataView(new ArrayBuffer(4));
  const rows = [];
  for (let start = 0; start < bytes.length; start += 2 * width) {
    const row = new Float64Array(width);
    for (let j = 0; j < width; j++) {
      scratch.setUint32(0, view.getUint16(start + 2 * j, true) << 16, true);
      row[j] = scratch.getFloat32(0, true);
    }
    rows.push(row);
  }
  return rows;
}

function dot(a, b) {
  let total = 0;
  for (let j = 0; j < a.length; j++) total += a[j] * b[j];
  return total;
}

// Match the prototype's three Lloyd iterations, evenly spaced initial centers
// and stable token ordering within labels. The small demo has two clusters.
function sortedValueIndices(values, tileSize) {
  const count = Math.ceil(values.length / tileSize);
  const width = values[0].length;
  let centers = Array.from(
    { length: count },
    (_, i) => values[Math.floor((i * values.length) / count)],
  );
  function labels() {
    return values.map((row) => {
      let best = 0,
        topScore = -Infinity;
      for (let i = 0; i < count; i++) {
        const score = 2 * dot(row, centers[i]) - dot(centers[i], centers[i]);
        if (score > topScore) {
          topScore = score;
          best = i;
        }
      }
      return best;
    });
  }
  for (let update = 0; update < 3; update++) {
    const groups = labels();
    const sizes = Array(count).fill(0);
    const sums = centers.map(() => new Float64Array(width));
    groups.forEach((label, i) => {
      sizes[label] += 1;
      for (let j = 0; j < width; j++) sums[label][j] += values[i][j];
    });
    centers = sums.map((sum, i) =>
      sizes[i] ? sum.map((x) => x / sizes[i]) : centers[i],
    );
  }
  const groups = labels();
  return groups.map((_, i) => i).sort((a, b) => groups[a] - groups[b] || a - b);
}

function e4m3(byte) {
  const exp = Math.floor(byte / 8),
    mantissa = byte % 8;
  return exp === 0 ? mantissa / 512 : 2 ** (exp - 7) * (1 + mantissa / 8);
}
const positiveFp8 = Array.from({ length: 127 }, (_, byte) => e4m3(byte));
function roundFp8(value) {
  const positive = Math.min(448, Math.abs(value));
  let left = 0,
    right = positiveFp8.length - 1;
  while (left < right) {
    const middle = Math.floor((left + right) / 2);
    if (positiveFp8[middle] < positive) left = middle + 1;
    else right = middle;
  }
  let byte = left;
  if (byte > 0) {
    const lowError = positive - positiveFp8[byte - 1],
      highError = positiveFp8[byte] - positive;
    if (
      lowError < highError ||
      (lowError === highError && (byte - 1) % 2 === 0)
    )
      byte--;
  }
  return Math.sign(value) * positiveFp8[byte];
}

function evenInteger(x) {
  const low = Math.floor(x);
  return x - low === 0.5 ? low + (low % 2 !== 0) : Math.round(x);
}

function calculateForwardAndBackward(rowIndex, sharpness) {
  const { q, k, v, width, tile, expected } = data.fixture;
  const query = bf16Rows(q, width)[rowIndex];
  const keys = bf16Rows(k, width);
  const values = bf16Rows(v, width);
  const order = sortedValueIndices(values, tile);
  const tiles = [];
  const scales = new Float64Array(width);
  for (let start = 0; start < order.length; start += tile) {
    const indices = order.slice(start, start + tile);
    const mean = new Float64Array(width);
    for (const i of indices)
      for (let j = 0; j < width; j++) mean[j] += values[i][j];
    for (let j = 0; j < width; j++) mean[j] /= indices.length;
    for (const i of indices)
      for (let j = 0; j < width; j++)
        scales[j] = Math.max(scales[j], Math.abs(values[i][j] - mean[j]));
    tiles.push({ indices, mean });
  }
  for (let j = 0; j < width; j++) scales[j] = scales[j] ? scales[j] / 448 : 1;
  let maximum = -Infinity,
    denominator = 0;
  const result = new Float64Array(width);
  const scoreLogits = new Float64Array(values.length);
  const encodedExp = new Float64Array(values.length);
  const prefixMaximum = new Float64Array(values.length);
  for (const { indices, mean } of tiles) {
    const scores = indices.map(
      (i) => (sharpness * dot(query, keys[i])) / Math.sqrt(width),
    );
    const nextMax = Math.max(maximum, ...scores);
    const carry = Math.exp(maximum - nextMax);
    for (let j = 0; j < width; j++) result[j] *= carry;
    denominator *= carry;
    scores.forEach((score, t) => {
      const shifted = score - nextMax;
      const exact = Math.exp(shifted);
      const code = Math.max(
        0,
        Math.min(120, evenInteger(shifted * (8 * Math.LOG2E) + 119.65)),
      );
      const approx = e4m3(code) / 256;
      scoreLogits[indices[t]] = score;
      encodedExp[indices[t]] = approx;
      prefixMaximum[indices[t]] = nextMax;
      for (let j = 0; j < width; j++) {
        const residual = values[indices[t]][j] - mean[j];
        result[j] +=
          approx * roundFp8(residual / scales[j]) * scales[j] + exact * mean[j];
      }
      denominator += exact;
    });
    maximum = nextMax;
  }
  for (let j = 0; j < width; j++) result[j] /= denominator;
  const reference = expected[String(sharpness)][rowIndex];
  const maxError = Math.max(
    ...result.map((x, j) => Math.abs(x - reference[j])),
  );
  const gradient = bf16Rows(data.fixture.upstream, width)[0];
  const dQ = new Float64Array(width);
  const dK = new Float64Array(values.length * width);
  const dV = new Float64Array(values.length * width);
  const outputDot = dot(gradient, result);
  for (const { indices, mean } of tiles) {
    let meanCorrection = 0;
    for (const i of indices) {
      const exact = Math.exp(scoreLogits[i] - maximum) / denominator;
      const rounded =
        (encodedExp[i] * Math.exp(prefixMaximum[i] - maximum)) / denominator;
      meanCorrection += exact - rounded;
      let valueDot = 0;
      for (let j = 0; j < width; j++) {
        const residual =
          roundFp8((values[i][j] - mean[j]) / scales[j]) * scales[j];
        valueDot += gradient[j] * (mean[j] + residual);
        dV[i * width + j] = rounded * gradient[j];
      }
      const scoreGradient = (exact * (valueDot - outputDot)) / Math.sqrt(width);
      for (let j = 0; j < width; j++) {
        dQ[j] += scoreGradient * keys[i][j];
        dK[i * width + j] = scoreGradient * sharpness * query[j];
      }
    }
    for (const i of indices)
      for (let j = 0; j < width; j++)
        dV[i * width + j] += (meanCorrection / indices.length) * gradient[j];
  }
  const oracle = data.fixture.adjoints[String(sharpness)][rowIndex];
  const gradientErrors = Object.entries({ dQ, dK, dV }).map(
    ([label, actual]) => {
      const bytes = Uint8Array.from(atob(oracle[label]), (c) =>
        c.charCodeAt(0),
      );
      const decoded = new DataView(bytes.buffer);
      let maxAbs = 0;
      for (let i = 0; i < actual.length; i++)
        maxAbs = Math.max(
          maxAbs,
          Math.abs(actual[i] - decoded.getFloat32(i * 4, true)),
        );
      return { label, count: actual.length, maxAbs };
    },
  );
  return { result, reference, maxError, gradientErrors };
}

function forward() {
  const row = select(
    "Query",
    "runQuery",
    [0, 1, 2],
    0,
    (x) => "Query " + (x + 1),
  );
  const sharpness = select(
    "Query amplitude",
    "runSharpness",
    [1, 4],
    1,
    (x) => x + "×",
  );
  stage.append(node("h3", "256 keys · FP64 arithmetic"));
  note(
    "The input contains fixed, seeded BF16 queries, keys and values. The button computes the grouped forward pass and the three input gradients for a fixed upstream vector on this device.",
  );
  const button = node("button", "Compute forward and backward", "compute");
  button.type = "button";
  stage.append(button);
  const output = node("div");
  output.setAttribute("aria-live", "polite");
  stage.append(output);
  button.addEventListener("click", () => {
    const { result, reference, maxError, gradientErrors } =
      calculateForwardAndBackward(row, sharpness);
    output.replaceChildren();
    const message =
      maxError < 1e-9
        ? "All 64 channels match the PyTorch reference within 1e−9."
        : "The local result exceeds the 1e−9 comparison tolerance.";
    output.append(
      node(
        "p",
        message +
          " Maximum absolute difference " +
          maxError.toExponential(2) +
          ".",
        "status",
      ),
    );
    const adjointCheck = node(
      "p",
      gradientErrors.every((x) => x.maxAbs < 1e-6)
        ? "All 32,832 gradient entries match the FP32-stored autograd oracle within 1e−6."
        : "One or more calculated gradients exceed the 1e−6 absolute tolerance.",
      "status",
    );
    output.append(adjointCheck);
    output.append(
      node(
        "p",
        gradientErrors
          .map((x) => x.label + " maximum error " + x.maxAbs.toExponential(2))
          .join(" · "),
        "note",
      ),
    );
    const preview = node("p", "First six output channels", "note");
    output.append(preview);
    const blocks = node("div", undefined, "scroll"),
      t = node("table"),
      b = node("tbody");
    for (const [name, values] of [
      ["Browser", result],
      ["PyTorch", reference],
    ]) {
      const tr = node("tr");
      tr.append(node("td", name));
      Array.from(values.slice(0, 6)).forEach((v) =>
        tr.append(node("td", v.toFixed(6))),
      );
      b.append(tr);
    }
    t.append(b);
    blocks.append(t);
    output.append(blocks);
  });
}
