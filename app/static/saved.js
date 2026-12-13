// Saved results page.
import { api, renderPrediction } from "./api.js";

const list = document.getElementById("saved-list");
const empty = document.getElementById("saved-empty");
const errorBox = document.getElementById("saved-error");

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function text(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = value;
  return node;
}

function renderItem(item) {
  const card = document.createElement("li");
  card.className = "card saved-item";

  const header = document.createElement("div");
  header.className = "saved-header";
  const when = new Date(item.created_at).toLocaleString();
  header.append(text("h2", "saved-date", when));

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "link danger";
  remove.textContent = "Delete";
  remove.setAttribute("aria-label", `Delete result saved ${when}`);
  remove.addEventListener("click", async () => {
    remove.disabled = true;
    try {
      await api.deleteSaved(item.id);
      card.remove();
      empty.hidden = list.children.length > 0;
    } catch (error) {
      showError(error.message);
      remove.disabled = false;
    }
  });
  header.append(remove);
  card.append(header);

  if (item.note) card.append(text("p", "saved-note", item.note));
  card.append(text("p", "saved-symptoms", `Symptoms: ${item.recognised_symptoms.join(", ")}`));

  if (item.predictions.length) {
    const predictions = document.createElement("ol");
    predictions.className = "predictions";
    predictions.append(...item.predictions.map(renderPrediction));
    card.append(predictions);
  }
  if (item.message) {
    const note = text("p", "notice", item.message);
    if (item.status !== "ok") note.classList.add("warning");
    card.append(note);
  }
  return card;
}

async function load() {
  try {
    const items = await api.listSaved();
    list.replaceChildren(...items.map(renderItem));
    empty.hidden = items.length > 0;
  } catch (error) {
    showError(error.message);
  }
}

load();
