// Symptom form and results page.
import { api, renderPrediction } from "./api.js";

const EMPTY_INPUT_MESSAGE = "Please enter at least one symptom";

const el = (id) => document.getElementById(id);
const form = el("symptom-form");
const input = el("symptom-input");
const options = el("symptom-options");
const chips = el("selected-symptoms");
const formError = el("form-error");
const checkButton = el("check-button");
const results = el("results");
const saveForm = el("save-form");
const saveButton = el("save-button");
const saveStatus = el("save-status");

const known = new Map();   // lower-case display name -> display name
let selected = [];         // display names, in the order entered
let lastChecked = null;    // symptoms behind the results on screen

function showError(message) {
  formError.textContent = message;
  formError.hidden = !message;
}

function renderChips() {
  chips.replaceChildren(...selected.map((name) => {
    const chip = document.createElement("li");
    chip.className = "chip";
    const label = document.createElement("span");
    label.textContent = name;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "chip-remove";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Remove ${name}`);
    remove.addEventListener("click", () => {
      selected = selected.filter((s) => s !== name);
      renderChips();
    });
    chip.append(label, remove);
    return chip;
  }));
}

// Adds the typed symptom. Returns false if it could not be added.
function addSymptom() {
  const text = input.value.trim();
  if (!text) return true;
  const match = known.get(text.toLowerCase());
  if (known.size && !match) {
    showError(`"${text}" is not in our symptom list. Please choose one of the suggestions.`);
    return false;
  }
  const name = match || text;
  if (!selected.includes(name)) selected.push(name);
  input.value = "";
  showError("");
  renderChips();
  return true;
}

function renderResults(result) {
  const list = el("prediction-list");
  const message = el("results-message");
  const unknown = el("unknown-symptoms");

  list.replaceChildren(...result.predictions.map(renderPrediction));
  el("confidence-help").hidden = result.predictions.length === 0;

  message.textContent = result.message || "";
  message.hidden = !result.message;
  message.classList.toggle("warning", result.status !== "ok");

  unknown.textContent = result.unknown_symptoms.length
    ? `Not recognised and ignored: ${result.unknown_symptoms.join(", ")}`
    : "";
  unknown.hidden = result.unknown_symptoms.length === 0;

  saveStatus.textContent = "";
  saveButton.disabled = false;
  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!addSymptom()) return;
  if (selected.length === 0) {
    showError(EMPTY_INPUT_MESSAGE);
    input.focus();
    return;
  }
  checkButton.disabled = true;
  checkButton.textContent = "Checking…";
  try {
    const result = await api.predict(selected);
    lastChecked = [...selected];
    renderResults(result);
  } catch (error) {
    results.hidden = true;
    showError(error.message);
  } finally {
    checkButton.disabled = false;
    checkButton.textContent = "Check symptoms";
  }
});

el("add-symptom").addEventListener("click", addSymptom);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && input.value.trim()) {
    event.preventDefault();  // Enter adds the symptom instead of submitting
    addSymptom();
  }
});

el("clear-button").addEventListener("click", () => {
  selected = [];
  lastChecked = null;
  input.value = "";
  showError("");
  renderChips();
  results.hidden = true;
});

saveForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!lastChecked) return;
  saveButton.disabled = true;
  saveStatus.textContent = "Saving…";
  try {
    await api.save(lastChecked, el("save-note").value.trim() || null);
    saveStatus.textContent = "Saved. ";
    const link = document.createElement("a");
    link.href = "/saved";
    link.textContent = "View saved results";
    saveStatus.append(link);
  } catch (error) {
    saveStatus.textContent = error.message;
    saveButton.disabled = false;
  }
});

async function loadSymptoms() {
  try {
    const symptoms = await api.symptoms();
    options.replaceChildren(...symptoms.map(({ name }) => {
      known.set(name.toLowerCase(), name);
      const option = document.createElement("option");
      option.value = name;
      return option;
    }));
  } catch (error) {
    showError(error.message);
  }
}

loadSymptoms();
