const PRESETS = {
  office: {
    building_use: "Office",
    sqm: 5000,
    lag_24: 120,
    lag_168: 115,
    avg_week: 110,
    temp: 24,
    dew: 15,
    wind: 3.2,
    hour: 14,
    day_of_week: 2,
    month: 7,
  },
  healthcare: {
    building_use: "Healthcare",
    sqm: 12000,
    lag_24: 290,
    lag_168: 285,
    avg_week: 270,
    temp: 28,
    dew: 18,
    wind: 2.5,
    hour: 13,
    day_of_week: 3,
    month: 8,
  },
  education: {
    building_use: "Education",
    sqm: 8000,
    lag_24: 95,
    lag_168: 92,
    avg_week: 80,
    temp: 19,
    dew: 11,
    wind: 4.0,
    hour: 10,
    day_of_week: 4,
    month: 10,
  },
};

const form = document.getElementById("predict-form");
const predictBtn = document.getElementById("predict-btn");
const errorMsg = document.getElementById("error-msg");

function formatDelta(val) {
  if (val === null || val === undefined) return "N/A";
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(1)}%`;
}

async function loadModelInfo() {
  const pill = document.getElementById("status-pill");
  try {
    const res = await fetch("/api/model-info");
    if (!res.ok) throw new Error("Failed to load model metadata");
    const info = await res.json();
    const m = info.test_metrics;

    pill.textContent = "Model Ready";
    document.getElementById("m-name").textContent = info.model_name;
    document.getElementById("m-cv").textContent = `${m["CV_RMSE_%"].toFixed(2)}%`;
    document.getElementById("m-baseline").textContent = `vs ${info.baseline_cv_rmse_pct.toFixed(2)}% baseline`;
    document.getElementById("m-r2").textContent = m.R2.toFixed(3);
    document.getElementById("m-mae").textContent = `${m.MAE.toFixed(2)} kWh`;

    const tbody = document.getElementById("bench-body");
    const entries = Object.entries(info.type_benchmarks).sort(
      (a, b) => a[1].cv_rmse_pct - b[1].cv_rmse_pct
    );
    tbody.innerHTML = entries
      .map(
        ([type, b]) => `
        <tr>
          <td>${type}</td>
          <td class="num"><strong>${b.cv_rmse_pct.toFixed(2)}%</strong></td>
          <td class="num">${b.baseline_cv_rmse_pct.toFixed(2)}%</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    pill.textContent = "API Offline";
    pill.style.background = "#fee2e2";
    pill.style.color = "#991b1b";
  }
}

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  for (const [key, value] of Object.entries(p)) {
    const el = document.getElementById(key);
    if (el) el.value = value;
  }
}

async function submitForecast(event) {
  if (event) event.preventDefault();
  errorMsg.hidden = true;
  predictBtn.disabled = true;
  predictBtn.textContent = "Predicting...";

  const payload = {
    building_use: document.getElementById("building_use").value,
    sqm: Number(document.getElementById("sqm").value),
    lag_24: Number(document.getElementById("lag_24").value),
    lag_168: Number(document.getElementById("lag_168").value),
    avg_week: Number(document.getElementById("avg_week").value),
    temp: Number(document.getElementById("temp").value),
    dew: Number(document.getElementById("dew").value),
    wind: Number(document.getElementById("wind").value),
    hour: Number(document.getElementById("hour").value),
    day_of_week: Number(document.getElementById("day_of_week").value),
    month: Number(document.getElementById("month").value),
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Invalid input");

    document.getElementById("pred-kwh").textContent = data.predicted_kwh.toLocaleString(undefined, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
    const dayType = data.is_weekend ? "Weekend" : "Weekday";
    document.getElementById("pred-meta").textContent =
      `${payload.building_use} • ${dayType} at ${String(payload.hour).padStart(2, "0")}:00 • ${data.model_name}`;

    document.getElementById("delta-yest").textContent = formatDelta(data.vs_yesterday_pct);
    document.getElementById("delta-week").textContent = formatDelta(data.vs_last_week_pct);
    document.getElementById("delta-int").textContent = `${data.intensity_kwh_per_sqm.toFixed(4)} kWh/m²`;

    const relBox = document.getElementById("reliability-box");
    relBox.hidden = false;
    document.getElementById("rel-title").textContent = `Reliability: ${data.reliability}`;
    document.getElementById("rel-text").textContent =
      `On test data, ${payload.building_use} buildings had ${data.type_cv_rmse_pct.toFixed(2)}% CV(RMSE) compared to ${data.type_baseline_cv_rmse_pct.toFixed(2)}% for the baseline.`;
  } catch (err) {
    errorMsg.textContent = err.message;
    errorMsg.hidden = false;
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Forecast 24h Ahead";
  }
}

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    applyPreset(btn.dataset.preset);
    submitForecast();
  });
});

form.addEventListener("submit", submitForecast);

loadModelInfo().then(() => submitForecast());
