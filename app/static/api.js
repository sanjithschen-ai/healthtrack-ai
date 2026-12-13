// Small wrapper around fetch: JSON in, JSON out, and readable error messages.

const NETWORK_ERROR = "Unable to reach the server. Please check it is running and try again.";
const GENERIC_ERROR = "Something went wrong. Please try again.";

async function request(path, { method = "GET", body } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error(NETWORK_ERROR);
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error((data && data.error) || GENERIC_ERROR);
  }
  return data;
}

export const api = {
  symptoms: () => request("/api/symptoms"),
  predict: (symptoms) => request("/api/predict", { method: "POST", body: { symptoms } }),
  save: (symptoms, note) => request("/api/results", { method: "POST", body: { symptoms, note } }),
  listSaved: () => request("/api/results"),
  deleteSaved: (id) => request(`/api/results/${encodeURIComponent(id)}`, { method: "DELETE" }),
};

// Shared rendering helper: one condition with a confidence bar.
export function renderPrediction({ condition, confidence }) {
  const item = document.createElement("li");
  item.className = "prediction";

  const name = document.createElement("span");
  name.className = "condition";
  name.textContent = condition;

  const value = document.createElement("span");
  value.className = "confidence";
  value.textContent = `${confidence.toFixed(1)}%`;

  const bar = document.createElement("div");
  bar.className = "bar";
  bar.setAttribute("role", "meter");
  bar.setAttribute("aria-label", `Model confidence for ${condition}`);
  bar.setAttribute("aria-valuemin", "0");
  bar.setAttribute("aria-valuemax", "100");
  bar.setAttribute("aria-valuenow", String(confidence));
  const fill = document.createElement("div");
  fill.className = "bar-fill";
  fill.style.width = `${Math.max(confidence, 1)}%`;
  bar.append(fill);

  item.append(name, value, bar);
  return item;
}
