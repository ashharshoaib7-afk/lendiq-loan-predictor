/**
 * LendIQ Custom Crisp SVG Data Visualizations
 * Zero external dependencies — works offline, scales cleanly at any DPI & print resolution.
 */

window.LendIQCharts = (function () {
  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /**
   * 1. Semi-circular LendIQ Health Score Gauge (0–100)
   */
  function renderHealthGauge(containerId, score, decision) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const clamped = Math.max(0, Math.min(100, Number(score) || 0));
    const cx = 100, cy = 96, r = 74;
    const startAngle = Math.PI;
    const endAngle = 0;
    const arcLen = Math.PI * r;
    const dashOffset = arcLen * (1 - clamped / 100);

    const strokeColor =
      decision === "APPROVED" ? "#059669" :
      decision === "MANUAL_REVIEW" ? "#d97706" : "#e11d48";

    const trackBg = "#e2e8f0";
    const bandLabel =
      clamped >= 80 ? "Strong Prime" :
      clamped >= 68 ? "Healthy" :
      clamped >= 56 ? "Borderline" :
      clamped >= 42 ? "Elevated Risk" : "High Risk";

    // Tick marks along arc
    let ticks = "";
    for (let i = 0; i <= 4; i++) {
      const a = startAngle - (i / 4) * Math.PI;
      const x1 = cx + (r - 12) * Math.cos(a);
      const y1 = cy - (r - 12) * Math.sin(a);
      const x2 = cx + (r - 7) * Math.cos(a);
      const y2 = cy - (r - 7) * Math.sin(a);
      ticks += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#cbd5e1" stroke-width="1.5" stroke-linecap="round"/>`;
    }

    const dArc = `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`;

    el.innerHTML = `
      <svg viewBox="0 0 200 120" width="100%" height="120" role="img" aria-label="LendIQ Health Score ${clamped}">
        <path d="${dArc}" fill="none" stroke="${trackBg}" stroke-width="14" stroke-linecap="round"/>
        <path d="${dArc}" fill="none" stroke="${strokeColor}" stroke-width="14" stroke-linecap="round"
              stroke-dasharray="${arcLen.toFixed(2)}" stroke-dashoffset="${dashOffset.toFixed(2)}"
              style="transition: stroke-dashoffset 0.55s cubic-bezier(.22,1,.36,1), stroke 0.25s ease;" />
        ${ticks}
        <text x="${cx}" y="${cy - 18}" text-anchor="middle" font-size="34" font-weight="800" fill="#0f172a" style="font-variant-numeric: tabular-nums;">${clamped}</text>
        <text x="${cx}" y="${cy + 1}" text-anchor="middle" font-size="11" font-weight="600" fill="#64748b">LendIQ Score / 100</text>
        <text x="${cx}" y="${cy + 17}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${strokeColor}">${bandLabel}</text>
        <text x="${cx - r}" y="${cy + 18}" text-anchor="middle" font-size="9.5" fill="#94a3b8">0</text>
        <text x="${cx + r}" y="${cy + 18}" text-anchor="middle" font-size="9.5" fill="#94a3b8">100</text>
      </svg>
    `;
  }

  /**
   * 2. Diverging Factor Attribution Bar Chart (Positive = Lowers Risk, Negative = Raises Risk)
   */
  function renderAttributionChart(containerId, factors) {
    const el = document.getElementById(containerId);
    if (!el || !factors || !factors.length) return;
    const rows = factors.slice(0, 8);
    const maxAbs = Math.max(...rows.map(f => Math.abs(f.score_points || 0)), 12);

    const W = 720;
    const rowH = 31;
    const H = rows.length * rowH + 38;
    const labelW = 242;
    const valColW = 78;
    const rightPad = 12;
    const plotX0 = labelW + 8;
    const plotW = W - plotX0 - valColW - rightPad;
    const midX = plotX0 + plotW / 2;

    let svgRows = "";
    rows.forEach((f, idx) => {
      const y = 12 + idx * rowH;
      const pts = Number(f.score_points) || 0;
      const barLen = (Math.abs(pts) / maxAbs) * (plotW / 2 - 6);
      const isPos = pts >= 0;
      const x = isPos ? midX : midX - barLen;
      const color = Math.abs(pts) < 1 ? "#cbd5e1" : isPos ? "#059669" : "#e11d48";
      const valText = pts > 0 ? `+${pts.toFixed(1)} pts` : `${pts.toFixed(1)} pts`;
      const rawLabel = String(f.label || "");
      const displayLabel = rawLabel.length > 31 ? rawLabel.slice(0, 29) + "…" : rawLabel;

      svgRows += `
        <g>
          <text x="${labelW - 6}" y="${y + 15.5}" text-anchor="end" font-size="11.5" font-weight="600" fill="#334155">${esc(displayLabel)}</text>
          <rect x="${plotX0}" y="${y + 4}" width="${plotW}" height="15" rx="4" fill="#f8fafc"/>
          <rect x="${x.toFixed(1)}" y="${y + 4}" width="${Math.max(barLen, 2.5).toFixed(1)}" height="15" rx="4" fill="${color}"/>
          <text x="${W - rightPad}" y="${y + 15.5}" text-anchor="end" font-size="11" font-weight="700" fill="${color}" style="font-variant-numeric: tabular-nums;">${valText}</text>
        </g>
      `;
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Feature Attribution Impact">
        <line x1="${midX}" y1="6" x2="${midX}" y2="${H - 24}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3 3"/>
        ${svgRows}
        <text x="${midX - plotW / 4}" y="${H - 6}" text-anchor="middle" font-size="10" font-weight="600" fill="#e11d48">← Increases Risk</text>
        <text x="${midX + plotW / 4}" y="${H - 6}" text-anchor="middle" font-size="10" font-weight="600" fill="#059669">Reduces Risk →</text>
        <text x="${W - rightPad}" y="${H - 6}" text-anchor="end" font-size="10" font-weight="600" fill="#94a3b8">Impact</text>
      </svg>
    `;
  }

  /**
   * 3. Amortization Stacked Annual Bar Chart (Principal vs Interest)
   */
  function renderAmortizationChart(containerId, annualSummary) {
    const el = document.getElementById(containerId);
    if (!el || !annualSummary || !annualSummary.length) return;

    const W = 680, H = 196;
    const padL = 54, padR = 20, padT = 36, padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxTotal = Math.max(...annualSummary.map(a => a.total_paid), 100);
    const n = annualSummary.length;
    const barGap = n > 20 ? 3 : n > 10 ? 6 : 16;
    const bw = Math.max(4, Math.min(64, (plotW - barGap * (n - 1)) / n));
    const startX = padL + (plotW - (bw * n + barGap * (n - 1))) / 2;
    const labelEvery = n > 24 ? 5 : n > 12 ? 3 : 1;

    let bars = "";
    annualSummary.forEach((row, i) => {
      const x = startX + i * (bw + barGap);
      const pH = (row.principal / maxTotal) * plotH;
      const iH = (row.interest / maxTotal) * plotH;
      const yInt = padT + plotH - pH - iH;
      const yPri = padT + plotH - pH;
      const showX = i === 0 || i === n - 1 || row.year % labelEvery === 0;
      const showTop = n <= 10 || (n <= 18 && i % 2 === 0);
      bars += `
        <g>
          <rect x="${x.toFixed(1)}" y="${yPri.toFixed(1)}" width="${bw.toFixed(1)}" height="${pH.toFixed(1)}" rx="${n > 20 ? 1.5 : 3}" fill="#0f172a"/>
          <rect x="${x.toFixed(1)}" y="${yInt.toFixed(1)}" width="${bw.toFixed(1)}" height="${iH.toFixed(1)}" rx="${n > 20 ? 1.5 : 3}" fill="#818cf8"/>
          ${showX ? `<text x="${(x + bw / 2).toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="${n > 20 ? 9.5 : 11}" font-weight="600" fill="#475569">Yr ${row.year}</text>` : ""}
          ${showTop ? `<text x="${(x + bw / 2).toFixed(1)}" y="${Math.max(padT - 5, yInt - 6).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="600" fill="#64748b">$${(row.total_paid / 1000).toFixed(1)}k</text>` : ""}
        </g>
      `;
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
        <g transform="translate(${W - 180}, 14)">
          <rect x="0" y="-8" width="10" height="10" rx="2" fill="#0f172a"/>
          <text x="15" y="1" font-size="11" fill="#475569" font-weight="600">Principal</text>
          <rect x="82" y="-8" width="10" height="10" rx="2" fill="#818cf8"/>
          <text x="97" y="1" font-size="11" fill="#475569" font-weight="600">Interest</text>
        </g>
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#cbd5e1" stroke-width="1"/>
        <text x="6" y="${padT + 8}" font-size="10" fill="#94a3b8">$${(maxTotal / 1000).toFixed(1)}k</text>
        <text x="6" y="${padT + plotH}" font-size="10" fill="#94a3b8">$0</text>
        ${bars}
      </svg>
    `;
  }

  /**
   * 4. ROC Curve Chart (Ensemble vs Logistic vs Random Diagonal)
   */
  function renderROCCurve(containerId, rocEns, rocLr) {
    const el = document.getElementById(containerId);
    if (!el || !rocEns) return;
    const W = 440, H = 230;
    const padL = 42, padR = 16, padT = 14, padB = 34;
    const pW = W - padL - padR, pH = H - padT - padB;
    const px = v => padL + v * pW;
    const py = v => padT + (1 - v) * pH;

    const toPath = pts => pts.map((p, i) => `${i === 0 ? "M" : "L"} ${px(p.x).toFixed(1)} ${py(p.y).toFixed(1)}`).join(" ");
    const areaPath = `${toPath(rocEns)} L ${px(1)} ${py(0)} L ${px(0)} ${py(0)} Z`;

    let grid = "";
    [0, 0.25, 0.5, 0.75, 1].forEach(t => {
      grid += `<line x1="${padL}" y1="${py(t).toFixed(1)}" x2="${W - padR}" y2="${py(t).toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
      grid += `<text x="${padL - 7}" y="${(py(t) + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#94a3b8">${(t * 100).toFixed(0)}%</text>`;
      grid += `<text x="${px(t).toFixed(1)}" y="${H - 18}" text-anchor="middle" font-size="9.5" fill="#94a3b8">${(t * 100).toFixed(0)}%</text>`;
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
        ${grid}
        <line x1="${px(0)}" y1="${py(0)}" x2="${px(1)}" y2="${py(1)}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4 4"/>
        <path d="${areaPath}" fill="rgba(79,70,229,0.09)"/>
        ${rocLr ? `<path d="${toPath(rocLr)}" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 2"/>` : ""}
        <path d="${toPath(rocEns)}" fill="none" stroke="#4f46e5" stroke-width="2.5" stroke-linecap="round"/>
        <text x="${padL + pW / 2}" y="${H - 4}" text-anchor="middle" font-size="10" font-weight="600" fill="#64748b">False Positive Rate</text>
        <text x="11" y="${padT + pH / 2}" text-anchor="middle" font-size="10" font-weight="600" fill="#64748b" transform="rotate(-90 11 ${padT + pH / 2})">True Positive Rate</text>
      </svg>
    `;
  }

  /**
   * 5. Calibration Reliability Curve (Predicted vs Observed PD)
   */
  function renderCalibrationCurve(containerId, bins) {
    const el = document.getElementById(containerId);
    if (!el || !bins || !bins.length) return;
    const W = 440, H = 230;
    const padL = 44, padR = 18, padT = 14, padB = 34;
    const pW = W - padL - padR, pH = H - padT - padB;
    const maxV = Math.max(0.5, ...bins.map(b => Math.max(b.predicted, b.observed))) * 1.08;
    const px = v => padL + (v / maxV) * pW;
    const py = v => padT + (1 - v / maxV) * pH;

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const v = (i / 4) * maxV;
      grid += `<line x1="${padL}" y1="${py(v).toFixed(1)}" x2="${W - padR}" y2="${py(v).toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
      grid += `<text x="${padL - 7}" y="${(py(v) + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#94a3b8">${(v * 100).toFixed(0)}%</text>`;
      grid += `<text x="${px(v).toFixed(1)}" y="${H - 18}" text-anchor="middle" font-size="9.5" fill="#94a3b8">${(v * 100).toFixed(0)}%</text>`;
    }

    const path = bins.map((b, i) => `${i === 0 ? "M" : "L"} ${px(b.predicted).toFixed(1)} ${py(b.observed).toFixed(1)}`).join(" ");
    const dots = bins.map(b => `<circle cx="${px(b.predicted).toFixed(1)}" cy="${py(b.observed).toFixed(1)}" r="4.2" fill="#059669" stroke="#fff" stroke-width="1.5"/>`).join("");

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
        ${grid}
        <line x1="${px(0)}" y1="${py(0)}" x2="${px(maxV)}" y2="${py(maxV)}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 4"/>
        <path d="${path}" fill="none" stroke="#059669" stroke-width="2.4"/>
        ${dots}
        <text x="${padL + pW / 2}" y="${H - 4}" text-anchor="middle" font-size="10" font-weight="600" fill="#64748b">Mean Predicted Default Rate</text>
        <text x="11" y="${padT + pH / 2}" text-anchor="middle" font-size="10" font-weight="600" fill="#64748b" transform="rotate(-90 11 ${padT + pH / 2})">Observed Default Rate</text>
      </svg>
    `;
  }

  /**
   * 6. Global Feature Importance Horizontal Bar Chart
   */
  function renderImportanceChart(containerId, items) {
    const el = document.getElementById(containerId);
    if (!el || !items || !items.length) return;
    const rows = items.slice(0, 9);
    const maxShare = Math.max(...rows.map(r => r.share_pct), 5);
    const W = 460, rowH = 24, H = rows.length * rowH + 16;
    const labelW = 165, barMaxW = W - labelW - 60;

    let svg = "";
    rows.forEach((r, i) => {
      const y = 8 + i * rowH;
      const bw = Math.max(2, (r.share_pct / maxShare) * barMaxW);
      const arrow = r.monotonic === -1 ? "↘" : r.monotonic === 1 ? "↗" : "·";
      const arrowColor = r.monotonic === -1 ? "#059669" : r.monotonic === 1 ? "#e11d48" : "#94a3b8";
      svg += `
        <text x="${labelW - 10}" y="${y + 14}" text-anchor="end" font-size="10.8" font-weight="600" fill="#334155">${esc(r.label)} <tspan fill="${arrowColor}" font-weight="800">${arrow}</tspan></text>
        <rect x="${labelW}" y="${y + 4}" width="${barMaxW}" height="12" rx="3" fill="#f1f5f9"/>
        <rect x="${labelW}" y="${y + 4}" width="${bw.toFixed(1)}" height="12" rx="3" fill="#4f46e5"/>
        <text x="${(labelW + bw + 6).toFixed(1)}" y="${y + 14}" font-size="10" font-weight="700" fill="#475569" style="font-variant-numeric: tabular-nums;">${r.share_pct.toFixed(1)}%</text>
      `;
    });

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${svg}</svg>`;
  }

  /**
   * 7. Score Separation Histogram (Repaid vs Defaulted)
   */
  function renderScoreDistribution(containerId, dist) {
    const el = document.getElementById(containerId);
    if (!el || !dist || !dist.length) return;
    const W = 440, H = 230;
    const padL = 40, padR = 12, padT = 16, padB = 34;
    const pW = W - padL - padR, pH = H - padT - padB;
    const maxVal = Math.max(...dist.map(d => Math.max(d.repaid, d.defaulted)), 10);
    const step = pW / dist.length;
    const bw = step * 0.42;

    let bars = "";
    dist.forEach((d, i) => {
      const x = padL + i * step;
      const gH = (d.repaid / maxVal) * pH;
      const bH = (d.defaulted / maxVal) * pH;
      bars += `<rect x="${(x + 1).toFixed(1)}" y="${(padT + pH - gH).toFixed(1)}" width="${bw.toFixed(1)}" height="${gH.toFixed(1)}" rx="2" fill="#059669" opacity="0.82"/>`;
      bars += `<rect x="${(x + 1 + bw).toFixed(1)}" y="${(padT + pH - bH).toFixed(1)}" width="${bw.toFixed(1)}" height="${bH.toFixed(1)}" rx="2" fill="#e11d48" opacity="0.82"/>`;
      if (i % 3 === 0) {
        bars += `<text x="${(x + step / 2).toFixed(1)}" y="${H - 18}" text-anchor="middle" font-size="9" fill="#94a3b8">${Math.round(d.mid * 100)}%</text>`;
      }
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
        <line x1="${padL}" y1="${padT + pH}" x2="${W - padR}" y2="${padT + pH}" stroke="#cbd5e1" stroke-width="1"/>
        ${bars}
        <text x="${padL + pW / 2}" y="${H - 4}" text-anchor="middle" font-size="10" font-weight="600" fill="#64748b">Predicted Default Probability (PD)</text>
      </svg>
    `;
  }

  /**
   * 8. Portfolio Threshold & Expected Net Profit Simulator Chart
   */
  function renderThresholdChart(containerId, simData, activeCutoff) {
    const el = document.getElementById(containerId);
    if (!el || !simData || !simData.length) return;
    const W = 900, H = 240;
    const padL = 66, padR = 54, padT = 20, padB = 36;
    const pW = W - padL - padR, pH = H - padT - padB;

    const minC = simData[0].cutoff, maxC = simData[simData.length - 1].cutoff;
    const profits = simData.map(d => d.expected_net_profit_per_1k);
    const minP = Math.min(0, ...profits);
    const maxP = Math.max(...profits, 10000);
    const maxRate = Math.max(0.25, ...simData.map(d => d.default_rate));

    const px = c => padL + ((c - minC) / Math.max(maxC - minC, 0.01)) * pW;
    const pyProfit = p => padT + (1 - (p - minP) / Math.max(maxP - minP, 1)) * pH;
    const pyRate = r => padT + (1 - r / maxRate) * pH;

    const profitPath = simData.map((d, i) => `${i === 0 ? "M" : "L"} ${px(d.cutoff).toFixed(1)} ${pyProfit(d.expected_net_profit_per_1k).toFixed(1)}`).join(" ");
    const defPath = simData.map((d, i) => `${i === 0 ? "M" : "L"} ${px(d.cutoff).toFixed(1)} ${pyRate(d.default_rate).toFixed(1)}`).join(" ");
    const zeroY = pyProfit(0);

    // Highlight active cutoff marker
    const closest = simData.reduce((best, cur) =>
      Math.abs(cur.cutoff - activeCutoff) < Math.abs(best.cutoff - activeCutoff) ? cur : best, simData[0]
    );
    const markerX = px(closest.cutoff);
    const markerY = pyProfit(closest.expected_net_profit_per_1k);

    let yTicks = "";
    for (let i = 0; i <= 4; i++) {
      const pVal = minP + (i / 4) * (maxP - minP);
      const y = pyProfit(pVal);
      yTicks += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#f1f5f9"/>`;
      yTicks += `<text x="${padL - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#4f46e5" font-weight="600">$${Math.round(pVal / 1000)}k</text>`;
      const rVal = (i / 4) * maxRate;
      yTicks += `<text x="${W - padR + 8}" y="${(pyRate(rVal) + 3).toFixed(1)}" font-size="9.5" fill="#e11d48" font-weight="600">${(rVal * 100).toFixed(0)}%</text>`;
    }

    let xTicks = "";
    [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50].forEach(c => {
      if (c >= minC && c <= maxC) {
        xTicks += `<text x="${px(c).toFixed(1)}" y="${H - 18}" text-anchor="middle" font-size="9.5" fill="#64748b">${Math.round(c * 100)}%</text>`;
      }
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
        ${yTicks}
        <line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${W - padR}" y2="${zeroY.toFixed(1)}" stroke="#cbd5e1" stroke-dasharray="3 3"/>
        <path d="${profitPath}" fill="none" stroke="#4f46e5" stroke-width="2.6" stroke-linecap="round"/>
        <path d="${defPath}" fill="none" stroke="#e11d48" stroke-width="2" stroke-dasharray="5 3"/>
        <line x1="${markerX.toFixed(1)}" y1="${padT}" x2="${markerX.toFixed(1)}" y2="${padT + pH}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="3 2"/>
        <circle cx="${markerX.toFixed(1)}" cy="${markerY.toFixed(1)}" r="5.5" fill="#4f46e5" stroke="#fff" stroke-width="2"/>
        ${xTicks}
        <text x="${padL + pW / 2}" y="${H - 3}" text-anchor="middle" font-size="10" font-weight="600" fill="#64748b">Approval PD Cutoff Threshold</text>
        <g transform="translate(${padL + 10}, 12)">
          <rect x="0" y="-7" width="14" height="3" fill="#4f46e5"/>
          <text x="18" y="-2" font-size="10" font-weight="700" fill="#4f46e5">Net Profit / 1k Apps (left axis)</text>
          <rect x="200" y="-7" width="14" height="3" fill="#e11d48"/>
          <text x="218" y="-2" font-size="10" font-weight="700" fill="#e11d48">Realized Default Rate (right axis)</text>
        </g>
      </svg>
    `;
  }

  return {
    renderHealthGauge,
    renderAttributionChart,
    renderAmortizationChart,
    renderROCCurve,
    renderCalibrationCurve,
    renderImportanceChart,
    renderScoreDistribution,
    renderThresholdChart,
  };
})();
