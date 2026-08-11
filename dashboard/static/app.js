const fmtUsd = (n) => (n ?? 0).toLocaleString("es-ES", { style: "currency", currency: "USD" });
const fmtPct = (n) => `${(n ?? 0).toFixed(2)}%`;
const pnlClass = (n) => (n >= 0 ? "positive" : "negative");

let equityChart = null;

async function fetchJson(url) {
    try {
        const res = await fetch(url);
        return await res.json();
    } catch (e) {
        console.error(`Error fetching ${url}:`, e);
        return null;
    }
}

async function refreshStatus() {
    const data = await fetchJson("/api/status");
    const badge = document.getElementById("status-badge");
    if (!data || data.error) {
        badge.textContent = "sin conexión al exchange";
        return;
    }
    badge.textContent = `conectado (${data.exchange})`;
    document.getElementById("equity-value").textContent = fmtUsd(data.equity_usd);
    document.getElementById("available-value").textContent = fmtUsd(data.available_usd);
    document.getElementById("margin-value").textContent = fmtUsd(data.used_margin_usd);
    document.getElementById("positions-count").textContent = data.open_positions.length;

    const tbody = document.querySelector("#positions-table tbody");
    tbody.innerHTML = "";
    for (const p of data.open_positions) {
        const row = document.createElement("tr");
        row.innerHTML = `
            <td>${p.symbol}</td>
            <td>${p.side}</td>
            <td>${p.quantity}</td>
            <td>${fmtUsd(p.entry_price)}</td>
            <td>${p.leverage}x</td>
            <td class="${pnlClass(p.unrealized_pnl_usd)}">${fmtUsd(p.unrealized_pnl_usd)}</td>
        `;
        tbody.appendChild(row);
    }
}

async function refreshEquityCurve() {
    const data = await fetchJson("/api/equity-curve");
    if (!data) return;

    const labels = data.map((d) => new Date(d.timestamp).toLocaleString("es-ES"));
    const values = data.map((d) => d.equity_usd);

    const ctx = document.getElementById("equityChart").getContext("2d");
    if (equityChart) {
        equityChart.data.labels = labels;
        equityChart.data.datasets[0].data = values;
        equityChart.update();
        return;
    }

    equityChart = new Chart(ctx, {
        type: "line",
        data: {
            labels,
            datasets: [
                {
                    label: "Equity (USD)",
                    data: values,
                    borderColor: "#58a6ff",
                    backgroundColor: "rgba(88, 166, 255, 0.1)",
                    tension: 0.25,
                    fill: true,
                    pointRadius: 0,
                },
            ],
        },
        options: {
            responsive: true,
            plugins: { legend: { display: false } },
            scales: {
                x: { ticks: { color: "#8b949e", maxTicksLimit: 8 }, grid: { color: "#2a2f3a" } },
                y: { ticks: { color: "#8b949e" }, grid: { color: "#2a2f3a" } },
            },
        },
    });
}

async function refreshTrades() {
    const data = await fetchJson("/api/trades");
    if (!data) return;
    const tbody = document.querySelector("#trades-table tbody");
    tbody.innerHTML = "";
    for (const t of data.slice(0, 30)) {
        const row = document.createElement("tr");
        row.innerHTML = `
            <td>${t.symbol}</td>
            <td>${t.side}</td>
            <td>${fmtUsd(t.entry_price)}</td>
            <td>${t.exit_price ? fmtUsd(t.exit_price) : "—"}</td>
            <td class="${pnlClass(t.pnl_usd ?? 0)}">${t.pnl_usd != null ? fmtUsd(t.pnl_usd) : "—"}</td>
            <td>${t.status}</td>
        `;
        tbody.appendChild(row);
    }
}

async function refreshEvents() {
    const data = await fetchJson("/api/events");
    if (!data) return;
    const tbody = document.querySelector("#events-table tbody");
    tbody.innerHTML = "";
    for (const e of data.slice(0, 30)) {
        const row = document.createElement("tr");
        row.innerHTML = `
            <td>${new Date(e.timestamp).toLocaleString("es-ES")}</td>
            <td>${e.level}</td>
            <td>${e.category}</td>
            <td>${e.message}</td>
        `;
        tbody.appendChild(row);
    }
}

async function refreshAll() {
    await Promise.all([refreshStatus(), refreshEquityCurve(), refreshTrades(), refreshEvents()]);
}

refreshAll();
setInterval(refreshAll, 10_000);
