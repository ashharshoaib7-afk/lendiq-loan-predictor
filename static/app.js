/**
 * LendIQ Interactive Frontend Application
 * Handles real-time scoring, what-if comparisons, portfolio CRUD, batch CSV scoring, and Model Lab.
 */

(function () {
  const state = {
    config: null,
    lastResult: null,
    baselineResult: null,
    metrics: null,
    batchResults: [],
    pfFilter: "",
    pfSearch: "",
    debounceTimer: null,
    activePreset: "consolidation",
    approveCutoff: 0.24,
  };

  // ---------- FORMATTERS ----------
  const fmtUSD = (n, decimals = 0) =>
    new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: "USD",
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    }).format(Number(n) || 0);

  const fmtPct = (v, d = 1) => `${(Number(v) * 100).toFixed(d)}%`;
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function toast(msg, type = "info") {
    const c = document.getElementById("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    c.appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  // ---------- API ----------
  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const err = await res.json();
        detail = err.detail || JSON.stringify(err);
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  // ---------- NAVIGATION ----------
  function setupTabs() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
        if (target === "portfolio") loadPortfolio();
        if (target === "model") loadModelLab();
      });
    });

    document.querySelectorAll(".subtab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const st = btn.dataset.subtab;
        document.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b === btn));
        document.getElementById("subtab-amort").classList.toggle("hidden", st !== "amort");
        document.getElementById("subtab-econ").classList.toggle("hidden", st !== "econ");
      });
    });

    document.getElementById("btn-print-memo").addEventListener("click", () => window.print());
  }

  // ---------- FORM SYNC ----------
  function updateScoreBandLabel(score) {
    const pill = document.getElementById("score-band-pill");
    const s = Number(score);
    let label = "Poor", bg = "#fff1f2", color = "#e11d48";
    if (s >= 800) { label = "Exceptional"; bg = "#ecfdf5"; color = "#059669"; }
    else if (s >= 740) { label = "Very Good"; bg = "#ecfdf5"; color = "#059669"; }
    else if (s >= 670) { label = "Good"; bg = "#eef2ff"; color = "#4f46e5"; }
    else if (s >= 580) { label = "Fair"; bg = "#fffbeb"; color = "#d97706"; }
    pill.textContent = label;
    pill.style.background = bg;
    pill.style.color = color;
  }

  function updateMaturityBadge() {
    const pill = document.getElementById("maturity-age-pill");
    if (!pill) return;
    const age = Number(document.getElementById("f-age").value) || 33;
    const term = Number(document.getElementById("f-term").value) || 36;
    const mat = age + term / 12;
    if (age < 18) {
      pill.textContent = "Under 18 (Ineligible)";
      pill.style.background = "#fff1f2";
      pill.style.color = "#e11d48";
    } else if (mat > 80) {
      pill.textContent = `Matures ${mat.toFixed(1)}y (>80 cap)`;
      pill.style.background = "#fff1f2";
      pill.style.color = "#e11d48";
    } else if (mat > 72) {
      pill.textContent = `Matures ${mat.toFixed(1)}y (Review)`;
      pill.style.background = "#fffbeb";
      pill.style.color = "#d97706";
    } else if (mat > 65) {
      pill.textContent = `Matures ${mat.toFixed(1)}y (Retire)`;
      pill.style.background = "#fff7ed";
      pill.style.color = "#ea580c";
    } else {
      pill.textContent = `Matures at ${mat.toFixed(1)}y`;
      pill.style.background = "#ecfdf5";
      pill.style.color = "#059669";
    }
  }

  function readFormPayload() {
    return {
      applicant_name: document.getElementById("f-name").value.trim() || "Applicant",
      age: Math.round(Number(document.getElementById("f-age").value) || 34),
      annual_income: Number(document.getElementById("f-income").value) || 3000,
      coapplicant_annual_income: Number(document.getElementById("f-co-income").value) || 0,
      employment_status: document.getElementById("f-emp-status").value,
      employment_years: Number(document.getElementById("f-emp-years").value) || 0,
      income_verified: document.getElementById("f-verified").checked,
      credit_score: Math.round(Number(document.getElementById("f-credit-score").value) || 700),
      credit_history_years: Number(document.getElementById("f-history").value) || 0,
      credit_utilization: Number(document.getElementById("f-util").value) || 0,
      open_credit_lines: Math.round(Number(document.getElementById("f-lines").value) || 0),
      delinquencies_2y: Math.round(Number(document.getElementById("f-delinq").value) || 0),
      inquiries_6m: Math.round(Number(document.getElementById("f-inq").value) || 0),
      public_records: Math.round(Number(document.getElementById("f-pubrec").value) || 0),
      home_ownership: document.getElementById("f-home").value,
      property_area: document.getElementById("f-area").value,
      education: document.getElementById("f-education").value,
      married: document.getElementById("f-married").checked,
      dependents: document.getElementById("f-dependents").value,
      monthly_debt_payments: Number(document.getElementById("f-debt").value) || 0,
      liquid_savings: Number(document.getElementById("f-savings").value) || 0,
      loan_amount: Number(document.getElementById("f-amount").value) || 1000,
      loan_term_months: Math.max(12, Math.min(480, Math.round(Number(document.getElementById("f-term").value) || 360))),
      loan_purpose: document.getElementById("f-purpose").value,
      has_cosigner: document.getElementById("f-cosigner").checked,
      approve_pd_cutoff: state.approveCutoff,
      review_pd_cutoff: Math.max(state.approveCutoff + 0.14, 0.46),
    };
  }

  function applyDataToForm(data) {
    document.getElementById("f-name").value = data.applicant_name ?? "Applicant";
    document.getElementById("f-age").value = data.age ?? 36;
    document.getElementById("f-income").value = data.annual_income;
    document.getElementById("f-co-income").value = data.coapplicant_annual_income ?? 0;
    document.getElementById("f-emp-status").value = data.employment_status;
    document.getElementById("f-emp-years").value = data.employment_years;
    document.getElementById("f-verified").checked = Boolean(data.income_verified);
    document.getElementById("f-married").checked = data.married !== undefined ? Boolean(data.married) : true;
    document.getElementById("f-cosigner").checked = Boolean(data.has_cosigner);
    document.getElementById("f-home").value = data.home_ownership ?? "mortgage";
    document.getElementById("f-area").value = data.property_area ?? "Semiurban";
    document.getElementById("f-education").value = data.education ?? "Graduate";
    document.getElementById("f-dependents").value = data.dependents ?? "0";

    document.getElementById("r-credit-score").value = data.credit_score;
    document.getElementById("f-credit-score").value = data.credit_score;
    document.getElementById("val-credit-score").textContent = data.credit_score;
    updateScoreBandLabel(data.credit_score);

    document.getElementById("r-util").value = data.credit_utilization;
    document.getElementById("f-util").value = data.credit_utilization;
    document.getElementById("val-util").textContent = `${Math.round(data.credit_utilization)}%`;

    document.getElementById("f-history").value = data.credit_history_years;
    document.getElementById("f-lines").value = data.open_credit_lines;
    document.getElementById("f-delinq").value = data.delinquencies_2y;
    document.getElementById("f-inq").value = data.inquiries_6m;
    document.getElementById("f-pubrec").value = data.public_records;
    document.getElementById("f-debt").value = data.monthly_debt_payments;
    document.getElementById("f-savings").value = data.liquid_savings;

    document.getElementById("f-amount").value = data.loan_amount;
    document.getElementById("r-amount").value = Math.min(500000, data.loan_amount);
    document.getElementById("val-amount").textContent = fmtUSD(data.loan_amount);

    document.getElementById("f-term").value = data.loan_term_months;
    document.querySelectorAll("#term-pills button").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.term) === Number(data.loan_term_months));
    });
    document.getElementById("f-purpose").value = data.loan_purpose;
    updateMaturityBadge();
  }

  function schedulePredict() {
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => runPredict(false), 180);
  }

  function setupFormEvents() {
    const rScore = document.getElementById("r-credit-score");
    rScore.addEventListener("input", () => {
      document.getElementById("f-credit-score").value = rScore.value;
      document.getElementById("val-credit-score").textContent = rScore.value;
      updateScoreBandLabel(rScore.value);
      schedulePredict();
    });

    const rUtil = document.getElementById("r-util");
    rUtil.addEventListener("input", () => {
      document.getElementById("f-util").value = rUtil.value;
      document.getElementById("val-util").textContent = `${rUtil.value}%`;
      schedulePredict();
    });

    const rAmt = document.getElementById("r-amount");
    const fAmt = document.getElementById("f-amount");
    rAmt.addEventListener("input", () => {
      fAmt.value = rAmt.value;
      document.getElementById("val-amount").textContent = fmtUSD(rAmt.value);
      schedulePredict();
    });
    fAmt.addEventListener("input", () => {
      rAmt.value = Math.min(500000, Math.max(10000, Number(fAmt.value) || 10000));
      document.getElementById("val-amount").textContent = fmtUSD(fAmt.value);
      schedulePredict();
    });

    document.getElementById("f-term").addEventListener("input", () => {
      const val = Number(document.getElementById("f-term").value) || 360;
      document.querySelectorAll("#term-pills button").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.term) === val);
      });
      updateMaturityBadge();
      schedulePredict();
    });

    document.querySelectorAll("#term-pills button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#term-pills button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("f-term").value = btn.dataset.term;
        updateMaturityBadge();
        schedulePredict();
      });
    });

    document.getElementById("f-age").addEventListener("input", () => {
      updateMaturityBadge();
      schedulePredict();
    });

    const cutoffSlider = document.getElementById("live-cutoff-slider");
    cutoffSlider.addEventListener("input", () => {
      state.approveCutoff = Number(cutoffSlider.value) / 100;
      document.getElementById("live-cutoff-label").textContent = `${cutoffSlider.value}%`;
      schedulePredict();
    });

    document.getElementById("loan-form").addEventListener("change", schedulePredict);
    document.getElementById("loan-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runPredict(false);
    });

    document.getElementById("btn-save-queue").addEventListener("click", saveToQueue);
    document.getElementById("btn-set-baseline").addEventListener("click", () => {
      if (state.lastResult) {
        state.baselineResult = state.lastResult;
        renderWhatIfCompare();
        toast("Current scenario pinned as baseline", "success");
      }
    });
    document.getElementById("btn-apply-max-safe").addEventListener("click", () => {
      if (state.lastResult && state.lastResult.max_safe_loan > 0) {
        const amt = state.lastResult.max_safe_loan;
        document.getElementById("f-amount").value = amt;
        document.getElementById("r-amount").value = Math.min(100000, amt);
        document.getElementById("val-amount").textContent = fmtUSD(amt);
        runPredict(false);
        toast(`Loan amount adjusted to max safe ${fmtUSD(amt)}`, "info");
      }
    });
  }

  // ---------- PREDICT & RENDER ----------
  async function runPredict(pinBaseline = false) {
    try {
      const payload = readFormPayload();
      const res = await api("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.lastResult = res;
      if (pinBaseline || !state.baselineResult) {
        state.baselineResult = res;
      }
      renderDecisionStudio(res);
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function saveToQueue() {
    const btn = document.getElementById("btn-save-queue");
    btn.disabled = true;
    try {
      const payload = readFormPayload();
      const saved = await api("/api/applications", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      toast(`Saved ${saved.id} (${saved.final_decision.replace("_", " ")}) to queue`, "success");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  }

  function renderDecisionStudio(r) {
    const hero = document.getElementById("hero-decision-card");
    hero.classList.remove("state-approved", "state-review", "state-declined");
    hero.classList.add(
      r.decision === "APPROVED" ? "state-approved" :
      r.decision === "MANUAL_REVIEW" ? "state-review" : "state-declined"
    );

    window.LendIQCharts.renderHealthGauge("health-gauge", r.health_score, r.decision);

    const decBadge = document.getElementById("out-decision-badge");
    decBadge.textContent = r.decision.replace("_", " ");
    decBadge.className = `decision-badge ${r.decision}`;

    const tierBadge = document.getElementById("out-tier-badge");
    tierBadge.textContent = `Tier ${r.risk_tier.code} · ${r.risk_tier.label}`;
    tierBadge.className = `tier-badge ${r.risk_tier.color}`;

    document.getElementById("out-applicant-heading").textContent = r.applicant_name;
    document.getElementById("out-decision-summary").textContent = r.decision_summary;

    document.getElementById("out-approval-prob").textContent = fmtPct(r.approval_probability, 1);
    document.getElementById("out-pd").textContent = fmtPct(r.pd, 2);
    document.getElementById("out-consensus").textContent =
      r.dataset_base_pd !== undefined ? `${(r.dataset_base_pd * 100).toFixed(1)}% base` : "—";

    // 5 Priority Underwriting Factors Spotlight
    const p5El = document.getElementById("priority-5-strip");
    const p5 = r.explainability.priority_factors || [];
    if (p5El && p5.length) {
      p5El.innerHTML = p5
        .map(
          (f) => `
          <div class="p5-card ${f.direction === "positive" ? "pos" : f.direction === "negative" ? "neg" : ""}">
            <span class="p5-name">${esc(f.name)}</span>
            <span class="p5-val mono">${esc(f.value)}</span>
            <span class="p5-pts mono ${f.direction === "positive" ? "pos" : f.direction === "negative" ? "neg" : "neutral"}">${f.impact_pts > 0 ? "+" : ""}${f.impact_pts.toFixed(1)} pts</span>
          </div>`
        )
        .join("");
    }

    // Policy flags
    const flagsEl = document.getElementById("out-policy-flags");
    if (r.policy_flags && r.policy_flags.length) {
      flagsEl.classList.remove("hidden");
      flagsEl.innerHTML = r.policy_flags
        .map(
          (f) => `
          <div class="flag-item ${f.severity}">
            <span>${f.severity === "decline" ? "⛔" : "⚠️"}</span>
            <div><strong>${esc(f.title)}</strong>${esc(f.message)}</div>
          </div>`
        )
        .join("");
    } else {
      flagsEl.classList.add("hidden");
      flagsEl.innerHTML = "";
    }

    // 4 Offer KPIs
    document.getElementById("out-apr").textContent = `${r.pricing.apr_pct.toFixed(2)}%`;
    document.getElementById("out-apr-sub").textContent = `Cutoff: ${fmtPct(r.thresholds.approve_pd_cutoff, 0)} PD`;
    document.getElementById("out-emi").textContent = fmtUSD(r.amortization.monthly_emi, 2);
    document.getElementById("out-emi-sub").textContent = `${r.input.loan_term_months} fixed monthly payments`;
    document.getElementById("out-interest").textContent = fmtUSD(r.amortization.total_interest, 0);
    document.getElementById("out-total-pay").textContent = `Total repaid: ${fmtUSD(r.amortization.total_payments, 0)}`;
    document.getElementById("out-max-safe").textContent = r.max_safe_loan > 0 ? fmtUSD(r.max_safe_loan) : "$0";

    const applyMaxBtn = document.getElementById("btn-apply-max-safe");
    const maxSub = document.getElementById("out-max-safe-sub");
    if (r.max_safe_loan > 0 && r.input.loan_amount > r.max_safe_loan) {
      applyMaxBtn.classList.remove("hidden");
      maxSub.classList.add("hidden");
    } else {
      applyMaxBtn.classList.add("hidden");
      maxSub.classList.remove("hidden");
      maxSub.textContent = r.max_safe_loan > 0 ? "Within safe DTI & PD cap" : "Reduce debt / raise score";
    }

    // APR Stack Breakdown
    const comp = r.pricing.components_pct;
    const segs = [
      { label: "Cost of Funds", val: comp.cost_of_funds, color: "#0f172a" },
      { label: "Servicing", val: comp.servicing, color: "#64748b" },
      { label: "Expected Loss", val: comp.expected_loss, color: "#e11d48" },
      { label: "Margin & Buffer", val: Math.max(0.2, comp.margin_and_buffer + comp.adjustments), color: "#4f46e5" },
    ];
    const sumSeg = segs.reduce((s, x) => s + Math.max(0, x.val), 0) || 1;
    document.getElementById("apr-breakdown-total").textContent = `${r.pricing.apr_pct.toFixed(2)}% APR`;
    document.getElementById("apr-stack-bar").innerHTML = segs
      .map((s) => `<div class="apr-seg" style="width:${(Math.max(0, s.val) / sumSeg) * 100}%;background:${s.color}" title="${s.label}: ${s.val.toFixed(2)}%"></div>`)
      .join("");
    document.getElementById("apr-stack-legend").innerHTML = segs
      .map(
        (s) => `
        <div class="apr-leg-item">
          <span class="apr-leg-left"><i class="apr-swatch" style="background:${s.color}"></i>${s.label}</span>
          <strong class="mono">${s.val.toFixed(2)}%</strong>
        </div>`
      )
      .join("");

    // Ratios strip
    const rt = r.ratios;
    const ratioItems = [
      { label: "Age at Loan Maturity", val: `${rt.age_at_maturity.toFixed(1)} yrs (Age ${Math.round(rt.age)})`, pct: Math.min(100, (rt.age_at_maturity / 85) * 100), color: rt.age_at_maturity > 80 || rt.age < 18 ? "#e11d48" : rt.age_at_maturity > 72 ? "#d97706" : "#059669" },
      { label: "Post-Loan DTI (quoted APR)", val: `${(rt.quoted_post_dti * 100).toFixed(1)}%`, pct: Math.min(100, (rt.quoted_post_dti / 0.65) * 100), color: rt.quoted_post_dti > 0.45 ? "#e11d48" : rt.quoted_post_dti > 0.36 ? "#d97706" : "#059669" },
      { label: "Loan-to-Income Ratio", val: `${(rt.loan_to_income * 100).toFixed(0)}%`, pct: Math.min(100, (rt.loan_to_income / 1.5) * 100), color: rt.loan_to_income > 0.8 ? "#e11d48" : rt.loan_to_income > 0.45 ? "#d97706" : "#4f46e5" },
      { label: "Liquid Cash Runway", val: `${rt.months_of_reserves.toFixed(1)} mo`, pct: Math.min(100, (rt.months_of_reserves / 12) * 100), color: rt.months_of_reserves < 2 ? "#e11d48" : rt.months_of_reserves < 5 ? "#d97706" : "#059669" },
      { label: "Pre-Loan DTI", val: `${(rt.pre_dti * 100).toFixed(1)}%`, pct: Math.min(100, (rt.pre_dti / 0.55) * 100), color: "#64748b" },
    ];
    document.getElementById("out-ratios").innerHTML = ratioItems
      .map(
        (it) => `
        <div class="ratio-row">
          <div class="ratio-head"><span>${it.label}</span><strong class="mono">${it.val}</strong></div>
          <div class="ratio-track"><div class="ratio-fill" style="width:${it.pct}%;background:${it.color}"></div></div>
        </div>`
      )
      .join("");

    // Explainability Chart & ECOA Details
    window.LendIQCharts.renderAttributionChart("chart-attribution", r.explainability.factors);
    const pos = r.explainability.top_positive || [];
    const neg = r.explainability.top_negative || [];
    document.getElementById("out-reasons-detail").innerHTML = `
      <div class="reason-col">
        <h5>Top Supporting Strengths</h5>
        ${pos.length ? pos.map(f => `<div class="reason-chip pos"><strong><span>${esc(f.label)}</span><span class="mono">+${f.score_points.toFixed(1)} pts</span></strong><span>${esc(f.detail)}</span></div>`).join("") : `<div class="muted">No major positive differentiators vs. median borrower.</div>`}
      </div>
      <div class="reason-col">
        <h5>Top Risk Drivers (Adverse Factors)</h5>
        ${neg.length ? neg.map(f => `<div class="reason-chip neg"><strong><span>${esc(f.label)}</span><span class="mono">${f.score_points.toFixed(1)} pts</span></strong><span>${esc(f.detail)}</span></div>`).join("") : `<div class="muted">No material negative risk drivers detected!</div>`}
      </div>
    `;

    // Actionable Coaching Tips
    const tips = r.explainability.improvement_tips || [];
    const tipsCard = document.getElementById("tips-card");
    if (tips.length) {
      tipsCard.classList.remove("hidden");
      document.getElementById("out-tips").innerHTML = tips
        .map(
          (t) => `
          <div class="tip-card">
            <div class="tip-title">${esc(t.title)}</div>
            <div class="tip-bottom">
              <span class="tip-gain mono">-${t.pd_reduction_pct.toFixed(1)}% PD → ${(t.new_pd * 100).toFixed(1)}%</span>
              <button type="button" class="link-btn" data-tip="${t.key}">Test this →</button>
            </div>
          </div>`
        )
        .join("");
      document.querySelectorAll("[data-tip]").forEach((btn) => {
        btn.addEventListener("click", () => applyTipScenario(btn.dataset.tip));
      });
    } else {
      tipsCard.classList.add("hidden");
    }

    renderWhatIfCompare();

    // Amortization & Unit Economics
    document.getElementById("amort-meta").textContent = `${fmtUSD(r.input.loan_amount)} · ${r.pricing.apr_pct.toFixed(2)}% APR · ${r.input.loan_term_months}m`;
    window.LendIQCharts.renderAmortizationChart("chart-amort", r.amortization.annual_summary);
    document.getElementById("out-amort-tbody").innerHTML = r.amortization.annual_summary
      .map(
        (a) => `
        <tr>
          <td><strong>Year ${a.year}</strong></td>
          <td class="num mono">${fmtUSD(a.principal, 2)}</td>
          <td class="num mono">${fmtUSD(a.interest, 2)}</td>
          <td class="num mono">${fmtUSD(a.total_paid, 2)}</td>
          <td class="num mono">${fmtUSD(a.ending_balance, 2)}</td>
        </tr>`
      )
      .join("");

    const ec = r.unit_economics;
    document.getElementById("out-econ-grid").innerHTML = `
      <div class="econ-item"><div class="econ-label">Interest Revenue</div><div class="econ-val mono" style="color:var(--emerald)">+${fmtUSD(ec.expected_interest_revenue, 0)}</div></div>
      <div class="econ-item"><div class="econ-label">Funding Cost</div><div class="econ-val mono">-${fmtUSD(ec.funding_cost, 0)}</div></div>
      <div class="econ-item"><div class="econ-label">Servicing Cost</div><div class="econ-val mono">-${fmtUSD(ec.servicing_cost, 0)}</div></div>
      <div class="econ-item"><div class="econ-label">Expected Credit Loss (PD×LGD)</div><div class="econ-val mono" style="color:var(--rose)">-${fmtUSD(ec.expected_credit_loss, 0)}</div></div>
      <div class="econ-item highlight"><div class="econ-label">Expected Net Profit</div><div class="econ-val mono">${ec.expected_net_profit >= 0 ? "+" : ""}${fmtUSD(ec.expected_net_profit, 0)}</div></div>
      <div class="econ-item"><div class="econ-label">Risk-Adj. Loan Return</div><div class="econ-val mono">${ec.expected_roi_pct.toFixed(2)}%</div></div>
    `;
  }

  function applyTipScenario(key) {
    if (!state.lastResult) return;
    const inp = { ...state.lastResult.input, applicant_name: state.lastResult.applicant_name };
    if (key === "util_25") inp.credit_utilization = 25;
    else if (key.startsWith("score_")) inp.credit_score = Number(key.replace("score_", "")) || 720;
    else if (key === "lower_loan") inp.loan_amount = Math.max(15000, Math.round((inp.loan_amount * 0.78) / 1000) * 1000);
    else if (key === "verify_income") inp.income_verified = true;
    else if (key === "add_cosigner") inp.has_cosigner = true;
    else if (key === "build_savings") inp.liquid_savings = Math.max(15000, inp.liquid_savings + 10000);
    else if (key === "reduce_debt") inp.monthly_debt_payments = Math.max(0, Math.round((inp.monthly_debt_payments * 0.75) / 50) * 50);
    else if (key.startsWith("shorten_term_")) inp.loan_term_months = Number(key.replace("shorten_term_", "")) || 24;
    applyDataToForm(inp);
    runPredict(false);
    toast("Counterfactual applied — compare delta in What-If card!", "info");
  }

  function renderWhatIfCompare() {
    const base = state.baselineResult;
    const curr = state.lastResult;
    if (!base || !curr) return;

    document.getElementById("wi-base-pd").textContent = `${(base.pd * 100).toFixed(2)}% PD`;
    document.getElementById("wi-base-meta").textContent = `${base.pricing.apr_pct.toFixed(2)}% APR · ${fmtUSD(base.amortization.monthly_emi)}/mo`;

    document.getElementById("wi-curr-pd").textContent = `${(curr.pd * 100).toFixed(2)}% PD`;
    document.getElementById("wi-curr-meta").textContent = `${curr.pricing.apr_pct.toFixed(2)}% APR · ${fmtUSD(curr.amortization.monthly_emi)}/mo`;

    const dPd = (curr.pd - base.pd) * 100;
    const dApr = curr.pricing.apr_pct - base.pricing.apr_pct;
    const slot = document.getElementById("wi-delta-slot");
    slot.classList.remove("good", "bad");
    if (dPd < -0.05) slot.classList.add("good");
    else if (dPd > 0.05) slot.classList.add("bad");

    document.getElementById("wi-delta-pd").textContent = `${dPd >= 0 ? "+" : ""}${dPd.toFixed(2)} pp`;
    document.getElementById("wi-delta-apr").textContent =
      Math.abs(dApr) < 0.01 ? "No APR change" : `APR ${dApr >= 0 ? "+" : ""}${dApr.toFixed(2)}%`;
  }

  // ---------- PORTFOLIO ----------
  async function loadPortfolio() {
    try {
      const qs = new URLSearchParams();
      if (state.pfFilter) qs.set("decision", state.pfFilter);
      if (state.pfSearch) qs.set("search", state.pfSearch);
      const data = await api(`/api/applications?${qs.toString()}`);
      const s = data.summary;
      document.getElementById("pf-total").textContent = s.total_applications;
      document.getElementById("pf-rate").textContent = fmtPct(s.approval_rate, 1);
      document.getElementById("pf-counts").textContent = `${s.approved_count} app · ${s.review_count} rev · ${s.declined_count} dec`;
      document.getElementById("pf-volume").textContent = fmtUSD(s.approved_volume);
      document.getElementById("pf-req-vol").textContent = `Requested: ${fmtUSD(s.total_requested_volume)}`;
      document.getElementById("pf-apr").textContent = s.avg_apr_approved ? `${s.avg_apr_approved.toFixed(2)}%` : "—";
      document.getElementById("pf-pd").textContent = `Avg PD: ${fmtPct(s.avg_pd_approved, 1)}`;
      document.getElementById("pf-profit").textContent = fmtUSD(s.expected_net_profit_approved);

      const tbody = document.getElementById("pf-tbody");
      if (!data.items.length) {
        tbody.innerHTML = `<tr><td colspan="11" style="text-align:center;color:var(--text-muted);padding:28px;">No matching loan applications found.</td></tr>`;
        return;
      }
      tbody.innerHTML = data.items
        .map(
          (row) => `
          <tr data-app-id="${row.id}">
            <td class="mono muted">${esc(row.id)}</td>
            <td><strong>${esc(row.applicant_name)}</strong><div class="muted">${row.age ? `${row.age}y · ` : ""}${esc(row.loan_purpose.replace(/_/g, " "))}</div></td>
            <td class="num mono">${fmtUSD(row.loan_amount)}</td>
            <td class="num mono">${row.credit_score}</td>
            <td class="num mono">${(row.post_dti * 100).toFixed(1)}%</td>
            <td class="num mono">${(row.pd * 100).toFixed(1)}%</td>
            <td><span class="tier-badge">${esc(row.risk_tier)}</span></td>
            <td class="num mono">${row.apr_pct.toFixed(2)}%</td>
            <td class="num mono" style="color:${row.expected_net_profit >= 0 ? "var(--emerald)" : "var(--rose)"}">${fmtUSD(row.expected_net_profit)}</td>
            <td><span class="decision-badge ${row.final_decision}">${row.final_decision.replace("_", " ")}</span></td>
            <td class="num"><button type="button" class="btn-danger-ghost" data-del-id="${row.id}" title="Delete">Delete</button></td>
          </tr>`
        )
        .join("");

      tbody.querySelectorAll("tr[data-app-id]").forEach((tr) => {
        tr.addEventListener("click", (e) => {
          if (e.target.dataset.delId) return;
          openDossier(tr.dataset.appId);
        });
      });
      tbody.querySelectorAll("button[data-del-id]").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
          e.stopPropagation();
          try {
            await api(`/api/applications/${btn.dataset.delId}`, { method: "DELETE" });
            toast("Application removed", "info");
            loadPortfolio();
          } catch (err) {
            toast(err.message, "error");
          }
        });
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function setupPortfolioEvents() {
    document.getElementById("pf-search").addEventListener("input", (e) => {
      state.pfSearch = e.target.value;
      clearTimeout(state.pfTimer);
      state.pfTimer = setTimeout(loadPortfolio, 200);
    });
    document.querySelectorAll("#pf-filter-pills button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#pf-filter-pills button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.pfFilter = btn.dataset.filter;
        loadPortfolio();
      });
    });
    document.getElementById("btn-refresh-pf").addEventListener("click", loadPortfolio);

    // Batch CSV
    const fileInput = document.getElementById("batch-file-input");
    const dropzone = document.getElementById("batch-dropzone");
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) uploadBatchCSV(fileInput.files[0]);
      fileInput.value = "";
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length) uploadBatchCSV(e.dataTransfer.files[0]);
    });
    document.getElementById("btn-export-batch").addEventListener("click", exportBatchCSV);
  }

  async function uploadBatchCSV(file) {
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await api(`/api/batch/score?approve_pd_cutoff=${state.approveCutoff}`, {
        method: "POST",
        body: fd,
      });
      state.batchResults = res.results || [];
      document.getElementById("batch-results-area").classList.remove("hidden");
      document.getElementById("btn-export-batch").classList.remove("hidden");

      const sm = res.summary;
      document.getElementById("batch-summary-strip").innerHTML = `
        <div class="batch-stat"><span>Rows Scored</span><strong class="mono">${sm.scored}</strong></div>
        <div class="batch-stat"><span>Approved</span><strong class="mono" style="color:var(--emerald)">${sm.approved}</strong></div>
        <div class="batch-stat"><span>Manual Review</span><strong class="mono" style="color:var(--amber)">${sm.manual_review}</strong></div>
        <div class="batch-stat"><span>Declined</span><strong class="mono" style="color:var(--rose)">${sm.declined}</strong></div>
        <div class="batch-stat"><span>Approved Volume</span><strong class="mono">${fmtUSD(sm.approved_volume)}</strong></div>
        <div class="batch-stat"><span>Exp. Net Profit</span><strong class="mono">${fmtUSD(sm.expected_net_profit)}</strong></div>
      `;
      document.getElementById("batch-tbody").innerHTML = state.batchResults
        .map(
          (r) => `
          <tr>
            <td class="mono muted">${r.row}</td>
            <td><strong>${esc(r.applicant_name)}</strong></td>
            <td class="num mono">${r.credit_score}</td>
            <td class="num mono">${fmtUSD(r.loan_amount)}</td>
            <td class="num mono">${(r.post_dti * 100).toFixed(1)}%</td>
            <td class="num mono">${(r.pd * 100).toFixed(1)}%</td>
            <td><span class="tier-badge">${esc(r.risk_tier)}</span></td>
            <td class="num mono">${r.apr_pct.toFixed(2)}%</td>
            <td class="num mono">${fmtUSD(r.expected_net_profit)}</td>
            <td><span class="decision-badge ${r.decision}">${r.decision.replace("_", " ")}</span></td>
          </tr>`
        )
        .join("");
      toast(`Scored ${sm.scored} applications from CSV${sm.errors ? ` (${sm.errors} skipped)` : ""}`, "success");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function exportBatchCSV() {
    if (!state.batchResults.length) return;
    const cols = Object.keys(state.batchResults[0]);
    const csv = [
      cols.join(","),
      ...state.batchResults.map((row) => cols.map((k) => `"${String(row[k] ?? "").replace(/"/g, '""')}"`).join(",")),
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "lendiq_scored_results.csv";
    a.click();
  }

  // ---------- DOSSIER MODAL ----------
  async function openDossier(appId) {
    try {
      const item = await api(`/api/applications/${appId}`);
      document.getElementById("dossier-id").textContent = item.id;
      document.getElementById("dossier-title").textContent = item.applicant_name;
      const body = document.getElementById("dossier-body");
      body.innerHTML = `
        <div class="decision-badges">
          <span class="decision-badge ${item.final_decision}">${item.final_decision.replace("_", " ")}</span>
          <span class="tier-badge">Tier ${esc(item.risk_tier)}</span>
          <span class="muted">System: ${esc(item.system_decision.replace("_", " "))}</span>
        </div>
        <div class="dossier-grid">
          <div class="dossier-kv"><span>Age / Maturity</span><strong class="mono">${item.age ?? "—"} yrs → ${((item.age ?? 36) + item.loan_term_months / 12).toFixed(1)}y</strong></div>
          <div class="dossier-kv"><span>Loan Request</span><strong class="mono">${fmtUSD(item.loan_amount)} · ${item.loan_term_months}m</strong></div>
          <div class="dossier-kv"><span>Credit Score</span><strong class="mono">${item.credit_score}</strong></div>
          <div class="dossier-kv"><span>Annual Income</span><strong class="mono">${fmtUSD(item.annual_income)}</strong></div>
          <div class="dossier-kv"><span>Default Risk (PD)</span><strong class="mono">${(item.pd * 100).toFixed(2)}%</strong></div>
          <div class="dossier-kv"><span>Quoted APR</span><strong class="mono">${item.apr_pct.toFixed(2)}%</strong></div>
        </div>
        <div class="override-box">
          <strong>Underwriter Decision Override</strong>
          <div class="field-grid cols-2">
            <div class="field">
              <label for="ov-decision">Final Decision</label>
              <select id="ov-decision">
                <option value="APPROVED" ${item.final_decision === "APPROVED" ? "selected" : ""}>Approved</option>
                <option value="MANUAL_REVIEW" ${item.final_decision === "MANUAL_REVIEW" ? "selected" : ""}>Manual Review</option>
                <option value="DECLINED" ${item.final_decision === "DECLINED" ? "selected" : ""}>Declined</option>
              </select>
            </div>
            <div class="field">
              <label for="ov-reviewer">Reviewer</label>
              <input type="text" id="ov-reviewer" value="${esc(item.reviewer === "LendIQ Engine" ? "Senior Underwriter" : item.reviewer)}" />
            </div>
            <div class="field span-2">
              <label for="ov-notes">Underwriting Notes / Conditions</label>
              <textarea id="ov-notes" rows="2" placeholder="Document verification, counter-offer terms, or override rationale…">${esc(item.notes)}</textarea>
            </div>
          </div>
          <div style="display:flex;gap:8px;justify-content:flex-end;">
            <button type="button" class="btn btn-secondary btn-sm" id="btn-load-into-form">Open in Simulator</button>
            <button type="button" class="btn btn-primary btn-sm" id="btn-save-override">Save Decision</button>
          </div>
        </div>
        <div>
          <strong style="display:block;font-size:12.5px;margin-bottom:6px;">Audit Trail</strong>
          <div class="audit-timeline">
            ${(item.audit_log || [])
              .map(
                (a) => `<div class="audit-entry"><div><strong>${esc(a.action)}</strong> — ${esc(a.detail)}</div><div class="meta">${esc(a.actor)} · ${new Date(a.timestamp).toLocaleString()}</div></div>`
              )
              .join("")}
          </div>
        </div>
      `;

      document.getElementById("dossier-modal").classList.remove("hidden");
      document.getElementById("btn-save-override").addEventListener("click", async () => {
        try {
          await api(`/api/applications/${item.id}/status`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              decision: document.getElementById("ov-decision").value,
              reviewer: document.getElementById("ov-reviewer").value || "Senior Underwriter",
              notes: document.getElementById("ov-notes").value,
            }),
          });
          toast(`Updated ${item.id}`, "success");
          closeDossier();
          loadPortfolio();
        } catch (err) {
          toast(err.message, "error");
        }
      });
      document.getElementById("btn-load-into-form").addEventListener("click", () => {
        applyDataToForm({ ...item.input, applicant_name: item.applicant_name });
        closeDossier();
        document.querySelector('.nav-tab[data-tab="underwrite"]').click();
        runPredict(true);
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function closeDossier() {
    document.getElementById("dossier-modal").classList.add("hidden");
  }

  // ---------- MODEL & RISK LAB ----------
  async function loadModelLab() {
    try {
      if (!state.metrics) {
        state.metrics = await api("/api/model/metrics");
      }
      const m = state.metrics;
      const p = m.production_metrics;

      document.getElementById("ml-model-name").textContent = m.model_name;
      const missingTotal = Object.values(m.dataset.missing_imputed || {}).reduce((a, b) => a + b, 0);
      document.getElementById("ml-dataset-desc").textContent =
        `Trained on your real CSV (${m.dataset.total_samples.toLocaleString()} loans · ${m.dataset.source_file || "dataset"}) — ` +
        `Approved: ${((m.dataset.approval_rate ?? (1 - m.dataset.default_rate)) * 100).toFixed(1)}% / Rejected: ${(m.dataset.default_rate * 100).toFixed(1)}% · ` +
        `${missingTotal} missing values imputed · Gender & Loan_ID excluded. ` +
        (m.dataset.age_policy_note || "");

      const monoTotal = Object.keys(m.monotonicity_audit.probes).length;
      const monoPassed = Object.values(m.monotonicity_audit.probes).filter((x) => x.passed).length;
      document.getElementById("ml-mono-badge").textContent =
        m.monotonicity_audit.all_passed ? `✓ ${monoPassed}/${monoTotal} Monotonic Checks Passed` : `${monoPassed}/${monoTotal} Monotonic Checks`;

      document.getElementById("ml-auc").textContent = p.roc_auc.toFixed(4);
      document.getElementById("ml-cv").textContent = `5-Fold CV: ${p.cv_roc_auc.toFixed(4)} ± ${p.cv_std.toFixed(3)}`;
      document.getElementById("ml-ks").textContent = p.ks_statistic.toFixed(4);
      document.getElementById("ml-gini").textContent = `Gini: ${p.gini.toFixed(4)}`;
      document.getElementById("ml-prauc").textContent = p.pr_auc.toFixed(4);
      document.getElementById("ml-brier").textContent = p.brier_score.toFixed(4);
      document.getElementById("ml-logloss").textContent = `Log-Loss: ${p.log_loss.toFixed(4)}`;
      document.getElementById("ml-f1").textContent = p.f1_at_opt.toFixed(4);
      document.getElementById("ml-prec-rec").textContent = `P ${(p.precision_at_opt_f1 * 100).toFixed(0)}% / R ${(p.recall_at_opt_f1 * 100).toFixed(0)}%`;

      // Leaderboard
      document.getElementById("ml-leaderboard-tbody").innerHTML = m.leaderboard
        .map(
          (row) => `
          <tr class="${row.production ? "row-prod" : ""}">
            <td><strong>${esc(row.name)}</strong>${row.production ? ` <span class="mini-pill" style="margin-left:6px">PROD</span>` : ""}<div class="muted">${esc(row.description)}</div></td>
            <td class="num mono"><strong>${row.roc_auc.toFixed(4)}</strong></td>
            <td class="num mono">${row.cv_roc_auc.toFixed(4)}</td>
            <td class="num mono">${row.pr_auc.toFixed(4)}</td>
            <td class="num mono">${row.ks_statistic.toFixed(4)}</td>
            <td class="num mono">${row.brier_score.toFixed(4)}</td>
            <td class="num mono">${row.log_loss.toFixed(4)}</td>
            <td class="num mono">${row.f1_at_opt.toFixed(4)}</td>
            <td class="num mono">${(row.precision_at_opt_f1 * 100).toFixed(1)}%</td>
            <td class="num mono">${(row.recall_at_opt_f1 * 100).toFixed(1)}%</td>
          </tr>`
        )
        .join("");

      // Threshold Simulator
      const optC = m.profit_optimal_cutoff;
      document.getElementById("sim-optimal-hint").textContent =
        `Profit-Optimal: ${(optC.cutoff * 100).toFixed(0)}% PD (${fmtUSD(optC.expected_net_profit_per_1k)} / 1k apps)`;
      updateThresholdSim(Number(document.getElementById("sim-cutoff-slider").value) / 100);

      // Diagnostic Curves
      window.LendIQCharts.renderROCCurve("chart-roc", m.curves.roc_ensemble, m.curves.roc_logistic);
      window.LendIQCharts.renderCalibrationCurve("chart-cal", m.curves.calibration);
      window.LendIQCharts.renderImportanceChart("chart-importance", m.feature_importance);
      window.LendIQCharts.renderScoreDistribution("chart-dist", m.score_distribution);

      // Monotonicity Audit Cards
      document.getElementById("ml-mono-grid").innerHTML = Object.entries(m.monotonicity_audit.probes)
        .map(([field, probe]) => {
          const pretty = field.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
          const dir = probe.direction === "decreasing" ? "Higher → Safer ↘" : "Higher → Riskier ↗";
          return `
            <div class="mono-card">
              <div class="mono-card-head">
                <span>${esc(pretty)}</span>
                <span class="${probe.passed ? "mono-pass" : "mono-fail"}">${probe.passed ? "PASS" : "CHECK"}</span>
              </div>
              <div class="mono-steps">${dir}<br/>PD: <span class="mono">${probe.predicted_pds.map(v => `${(v * 100).toFixed(1)}%`).join(" → ")}</span></div>
            </div>`;
        })
        .join("");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function updateThresholdSim(cutoff) {
    if (!state.metrics) return;
    const sim = state.metrics.threshold_simulation;
    const pt = sim.reduce((best, cur) =>
      Math.abs(cur.cutoff - cutoff) < Math.abs(best.cutoff - cutoff) ? cur : best, sim[0]
    );
    document.getElementById("sim-cutoff-val").textContent = `${(pt.cutoff * 100).toFixed(1)}%`;
    document.getElementById("sk-approval").textContent = fmtPct(pt.approval_rate, 1);
    document.getElementById("sk-default").textContent = fmtPct(pt.default_rate, 1);
    document.getElementById("sk-apr").textContent = pt.avg_apr ? `${(pt.avg_apr * 100).toFixed(2)}%` : "—";
    document.getElementById("sk-vol").textContent = fmtUSD(pt.approved_volume_per_1k);
    document.getElementById("sk-profit").textContent = fmtUSD(pt.expected_net_profit_per_1k);
    window.LendIQCharts.renderThresholdChart("chart-threshold", sim, pt.cutoff);
  }

  function setupModelEvents() {
    const slider = document.getElementById("sim-cutoff-slider");
    slider.addEventListener("input", () => updateThresholdSim(Number(slider.value) / 100));
    document.getElementById("btn-jump-optimal").addEventListener("click", () => {
      if (!state.metrics) return;
      const optPct = Math.round(state.metrics.profit_optimal_cutoff.cutoff * 100);
      slider.value = optPct;
      updateThresholdSim(optPct / 100);
    });
    document.getElementById("btn-close-dossier").addEventListener("click", closeDossier);
    document.getElementById("dossier-modal").addEventListener("click", (e) => {
      if (e.target.id === "dossier-modal") closeDossier();
    });
  }

  // ---------- INIT ----------
  async function init() {
    setupTabs();
    setupFormEvents();
    setupPortfolioEvents();
    setupModelEvents();

    try {
      const [cfg, health] = await Promise.all([api("/api/config"), api("/api/health")]);
      state.config = cfg;
      state.approveCutoff = cfg.defaults.approve_pd_cutoff;
      const cutoffPct = Math.round(state.approveCutoff * 100);
      document.getElementById("live-cutoff-slider").value = cutoffPct;
      document.getElementById("live-cutoff-label").textContent = `${cutoffPct}%`;

      if (health.roc_auc) {
        document.getElementById("header-model-pill").innerHTML =
          `<span class="status-dot"></span><span>Ensemble · AUC ${Number(health.roc_auc).toFixed(3)}</span>`;
      }

      // Render Presets
      const pc = document.getElementById("presets-container");
      pc.innerHTML = cfg.presets
        .map(
          (p) => `
          <button type="button" class="preset-chip ${p.id === state.activePreset ? "active" : ""}" data-preset="${p.id}">
            <span>${esc(p.label)}</span>
            <span class="badge-mini">${esc(p.badge)}</span>
          </button>`
        )
        .join("");
      pc.querySelectorAll(".preset-chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          const preset = cfg.presets.find((x) => x.id === btn.dataset.preset);
          if (!preset) return;
          state.activePreset = preset.id;
          pc.querySelectorAll(".preset-chip").forEach((b) => b.classList.toggle("active", b === btn));
          applyDataToForm(preset.data);
          runPredict(true);
        });
      });

      const initialPreset = cfg.presets.find((x) => x.id === state.activePreset) || cfg.presets[0];
      if (initialPreset) applyDataToForm(initialPreset.data);
      await runPredict(true);
    } catch (err) {
      toast(`Failed to initialize LendIQ: ${err.message}`, "error");
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
