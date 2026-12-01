"use strict";

const MAX_BYTES = 4_000_000; // Vercel limits request bodies to 4.5 MB.
const MAX_SIDE = 1024;
const $ = (id) => document.getElementById(id);
const drop = $("drop");
const input = $("file");
const samples = document.querySelectorAll(".sample");

function setBusy(busy) {
  drop.classList.toggle("busy", busy);
  input.disabled = busy;
  samples.forEach((button) => { button.disabled = busy; });
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

// Large files are reduced in the browser. The model only sees 224x224 pixels.
async function prepare(file) {
  if (file.size <= MAX_BYTES) return file;
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    throw new Error("This file is over 4 MB and your browser can't shrink it. Save it as a smaller PNG or JPEG.");
  }
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const context = canvas.getContext("2d");
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("Could not process this image.");
  return blob;
}

function percent(score) {
  return `${(score * 100).toFixed(1)}%`;
}

function show(result) {
  $("original").src = result.image;
  $("overlay").src = result.overlay;
  $("overlay").alt = `Grad-CAM overlay for ${result.top_finding}`;
  $("caption").textContent = `Grad-CAM: ${result.top_finding}`;
  const sorted = [...result.scores].sort((a, b) => b.score - a.score);
  $("scores").replaceChildren(...sorted.map(({ name, score }) => {
    const row = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = name;
    const value = document.createElement("span");
    value.textContent = percent(score);
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("i");
    fill.style.width = percent(score);
    bar.append(fill);
    row.append(label, value, bar);
    return row;
  }));
  $("results").hidden = false;
  setStatus(`Highest score: ${sorted[0].name}, ${percent(sorted[0].score)}`);
}

async function analyze(file) {
  if (!file || drop.classList.contains("busy")) return;
  setBusy(true);
  $("results").hidden = true;
  setStatus(`Analyzing ${file.name}… The first run can take several seconds.`);
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: await prepare(file),
    });
    const result = await response.json().catch(() => null);
    if (!response.ok || !result) {
      const detail = result && typeof result.detail === "string" ? result.detail : null;
      throw new Error(detail || `The server could not analyze this image (error ${response.status}).`);
    }
    show(result);
  } catch (error) {
    const offline = error instanceof TypeError;
    setStatus(offline ? "Could not reach the server. Check your connection and try again." : error.message, true);
  } finally {
    setBusy(false);
    input.value = ""; // Allow choosing the same file again.
  }
}

input.addEventListener("change", () => analyze(input.files[0]));
drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  analyze(event.dataTransfer.files[0]);
});

samples.forEach((button) => button.addEventListener("click", async () => {
  const source = button.dataset.src;
  setBusy(true);
  setStatus("Loading sample…");
  let file;
  try {
    const response = await fetch(source);
    if (!response.ok) throw new Error();
    file = new File([await response.blob()], source.split("/").pop());
  } catch {
    setStatus("Could not load the sample image.", true);
  }
  setBusy(false);
  if (file) analyze(file);
}));
