const tabs = document.querySelectorAll("nav button");
const sections = document.querySelectorAll("main .tab");

tabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    tabs.forEach((b) => b.classList.remove("active"));
    sections.forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    const target = document.getElementById(btn.dataset.tab);
    target.classList.add("active");
    if (btn.dataset.tab === "history") loadHistory();
    if (btn.dataset.tab === "stats") loadStats();
  });
});

// Default datetimes: scheduled today, appointment in 7 days
const now = new Date();
const future = new Date(now.getTime() + 7 * 24 * 60 * 60 * 1000);
const fmt = (d) => d.toISOString().slice(0, 16);
document.querySelector("input[name=scheduled_day]").value = fmt(now);
document.querySelector("input[name=appointment_day]").value = fmt(future);

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target;
  const data = {
    gender: form.gender.value,
    age: parseInt(form.age.value, 10),
    scheduled_day: new Date(form.scheduled_day.value).toISOString(),
    appointment_day: new Date(form.appointment_day.value).toISOString(),
    scholarship: form.scholarship.checked ? 1 : 0,
    hypertension: form.hypertension.checked ? 1 : 0,
    diabetes: form.diabetes.checked ? 1 : 0,
    alcoholism: form.alcoholism.checked ? 1 : 0,
    handicap: form.handicap.checked ? 1 : 0,
    sms_received: form.sms_received.checked ? 1 : 0,
    neighbourhood: form.neighbourhood.value || null,
  };

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      alert("Prediction failed: " + JSON.stringify(err.detail));
      return;
    }
    const out = await res.json();
    const result = document.getElementById("result");
    const badge = document.getElementById("risk-badge");
    badge.textContent = out.risk_level + " RISK";
    badge.className = "risk-badge " + out.risk_level;
    document.getElementById("probability").textContent =
      (out.probability * 100).toFixed(1) + "%";
    document.getElementById("recommendation").textContent = out.recommendation;
    result.classList.remove("hidden");
  } catch (err) {
    alert("Network error: " + err.message);
  }
});

async function loadHistory() {
  const tbody = document.querySelector("#history-table tbody");
  tbody.innerHTML = '<tr><td colspan="4">Loading…</td></tr>';
  try {
    const res = await fetch("/history");
    const rows = await res.json();
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="4">No predictions yet.</td></tr>';
      return;
    }
    tbody.innerHTML = rows
      .map(
        (r) => `<tr>
          <td>${new Date(r.timestamp).toLocaleString()}</td>
          <td><span class="risk-badge ${r.risk_level}">${r.risk_level}</span></td>
          <td>${(r.probability * 100).toFixed(1)}%</td>
          <td>${r.recommendation}</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="4">Failed to load: ${err.message}</td></tr>`;
  }
}

async function loadStats() {
  const cards = document.getElementById("stats-cards");
  cards.innerHTML = "Loading…";
  try {
    const res = await fetch("/stats");
    const s = await res.json();
    const items = [
      ["Total predictions", s.total_predictions ?? 0],
      ["High risk", s.high_risk_count ?? 0],
      ["Medium risk", s.medium_risk_count ?? 0],
      ["Low risk", s.low_risk_count ?? 0],
      [
        "Avg probability",
        s.average_probability != null
          ? (s.average_probability * 100).toFixed(1) + "%"
          : "—",
      ],
      ["Last trained", s.last_trained ? new Date(s.last_trained).toLocaleString() : "—"],
    ];
    cards.innerHTML = items
      .map(
        ([label, value]) =>
          `<div class="card"><div class="label">${label}</div><div class="value">${value}</div></div>`
      )
      .join("");
  } catch (err) {
    cards.innerHTML = `<div class="card">Failed: ${err.message}</div>`;
  }
}
