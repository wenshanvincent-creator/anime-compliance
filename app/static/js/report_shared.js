/** 画师报告 / 风险徽章等公共渲染（demo 与 monitor 报告页共用） */

export const $ = (sel, root = document) => root.querySelector(sel);

export function riskClass(level) {
  if (level === "high") return "high";
  if (level === "medium") return "medium";
  return "low";
}

export function scopeLabel(s, mode, locale = "zh") {
  if (locale === "en") {
    if (mode === "feature_first") {
      const map = {
        in_scope: "Scope ref · in-library",
        out_of_scope: "Scope ref · out-of-library",
        selective_reject: "Low feature confidence · review",
      };
      return map[s] || s;
    }
    const map = {
      in_scope: "in_scope",
      out_of_scope: "out_of_scope",
      selective_reject: "selective_reject",
    };
    return map[s] || s;
  }
  if (mode === "feature_first") {
    const map = {
      in_scope: "归属参考·库内",
      out_of_scope: "归属参考·库外",
      selective_reject: "特征置信不足·人工复核",
    };
    return map[s] || s;
  }
  const map = {
    in_scope: "库内 in_scope",
    out_of_scope: "库外 out_of_scope",
    selective_reject: "选择性拒识",
  };
  return map[s] || s;
}

export function scopeBadgeClass(s) {
  if (s === "selective_reject" || s === "out_of_scope") return "reject";
  return "scope";
}

export function fmtPct(v) {
  return v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(3);
}

export function animateBars(root) {
  if (!root) return;
  requestAnimationFrame(() => {
    root.querySelectorAll(".bar-fill, .metric-fill").forEach((el) => {
      const w = el.dataset.width;
      if (w) el.style.width = w;
    });
  });
}

/**
 * 风险 / 合规 / 部位徽章 + 顶栏摘要
 * @param {object} data detect payload
 * @param {object} [opts]
 * @param {string} [opts.uploadMode]
 */
export function renderHeroStatus(data, opts = {}) {
  const risk = data.risk_level || "low";
  const scope = data.compliance_status || "unknown";
  const mode = data.screening_mode || "character_first";
  const uploadMode = opts.uploadMode || data.upload_mode || "original";
  const locale = opts.locale || "zh";
  const en = locale === "en";

  document.body.classList.toggle("is-doujin", uploadMode === "doujin");
  const appEl = $(".app");
  if (appEl) appEl.classList.toggle("is-doujin", uploadMode === "doujin");

  const modeChip = $("#modeChip");
  if (modeChip) {
    modeChip.textContent = uploadMode === "doujin" ? "doujin_ref" : mode;
    modeChip.classList.toggle("ok", mode === "feature_first");
  }

  const schemeChip = $("#schemeChip");
  if (schemeChip && data.scheme) schemeChip.textContent = data.scheme;

  const rb = $("#riskBadge");
  if (rb) {
    rb.textContent = risk;
    rb.className = "badge " + riskClass(risk);
  }

  const sb = $("#scopeBadge");
  if (sb) {
    if (uploadMode === "doujin") {
      sb.textContent = en ? "Fanart ref · no ownership claim" : "同人参考·不认定归属";
      sb.className = "badge badge-muted";
    } else {
      sb.textContent = scopeLabel(scope, mode, locale);
      sb.className = "badge " + scopeBadgeClass(scope);
    }
  }

  const fb = $("#featureBadge");
  if (fb) {
    fb.textContent = data.feature_risk_status || "—";
    fb.className = "badge badge-muted";
  }

  const top = (data.top_matches || [])[0];
  const topMatch = $("#topMatch");
  if (topMatch) {
    if (!top) {
      topMatch.textContent = "";
    } else if (en) {
      topMatch.textContent =
        uploadMode === "doujin"
          ? `Region anchor: ${top.character_name} (${fmtPct(top.similarity)}) · not character ID`
          : `Visual anchor: ${top.character_name} (${fmtPct(top.similarity)}) · risk follows region features`;
    } else {
      topMatch.textContent =
        uploadMode === "doujin"
          ? `部位对照锚点：${top.character_name}（${fmtPct(top.similarity)}）· 非角色认定`
          : `视觉锚点：${top.character_name}（${fmtPct(top.similarity)}）· 风险以部位特征为准`;
    }
  }

  const marginLine = $("#marginLine");
  if (marginLine) {
    marginLine.textContent = en
      ? `Confidence margin: ${fmtPct(data.confidence_margin)} · scheme ${data.scheme || "—"} · ${mode}`
      : `置信 margin：${fmtPct(data.confidence_margin)} · 方案 ${data.scheme || "—"} · ${mode}`;
  }
}

export function renderOod(ood, opts = {}) {
  const locale = opts.locale || "zh";
  const en = locale === "en";
  const grid = $("#oodGrid");
  const reasons = $("#oodReasons");
  if (!grid || !reasons) return;
  grid.innerHTML = "";
  reasons.innerHTML = "";
  if (!ood) {
    grid.innerHTML = en
      ? '<p class="meta-line">No OOD data</p>'
      : '<p class="meta-line">无 OOD 数据</p>';
    return;
  }

  const yn = (v) => (en ? (v ? "yes" : "no") : v ? "是" : "否");
  const stats = en
    ? [
        ["In-library", yn(ood.in_library)],
        ["is_unknown", yn(ood.is_unknown)],
        ["OOD binary", fmtPct(ood.ood_binary_probability)],
        ["Nearest OOD", fmtPct(ood.nearest_ood_similarity)],
        ["OOD margin", fmtPct(ood.ood_gallery_margin)],
        ["Nearest gallery", fmtPct(ood.nearest_gallery_similarity)],
      ]
    : [
        ["库内判定", yn(ood.in_library)],
        ["is_unknown", yn(ood.is_unknown)],
        ["二分类 OOD", fmtPct(ood.ood_binary_probability)],
        ["库外最近邻", fmtPct(ood.nearest_ood_similarity)],
        ["OOD margin", fmtPct(ood.ood_gallery_margin)],
        ["库内最近邻", fmtPct(ood.nearest_gallery_similarity)],
      ];
  stats.forEach(([key, val]) => {
    const div = document.createElement("div");
    div.className = "ood-stat";
    div.innerHTML = `<div class="key">${key}</div><div class="val">${val}</div>`;
    grid.appendChild(div);
  });

  (ood.reasons || []).forEach((r) => {
    const li = document.createElement("li");
    li.textContent = r;
    reasons.appendChild(li);
  });
}

export function renderTop3(matches, opts = {}) {
  const locale = opts.locale || "zh";
  const en = locale === "en";
  const root = $("#top3Bars");
  if (!root) return;
  root.innerHTML = "";
  const list = (matches || []).slice(0, 3);
  if (!list.length) {
    root.innerHTML = en
      ? '<p class="meta-line">No matches</p>'
      : '<p class="meta-line">无匹配</p>';
    return;
  }
  const max = Math.max(...list.map((m) => m.similarity || 0), 0.001);
  list.forEach((m) => {
    const pct = ((m.similarity || 0) / max) * 100;
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-label"><span>${m.character_name}</span><span>${fmtPct(m.similarity)}</span></div>
      <div class="bar-track"><div class="bar-fill" data-width="${pct}%"></div></div>`;
    root.appendChild(row);
  });
  animateBars(root);
}

export function renderRegional(hits) {
  const card = $("#regionalCard");
  const body = $("#regionalBody");
  if (!card || !body) return;
  body.innerHTML = "";
  if (!hits?.length) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  hits.slice(0, 14).forEach((h) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${h.region || "—"}</td><td>${h.character_name || "—"}</td><td>${fmtPct(h.similarity)}</td>`;
    body.appendChild(tr);
  });
}

export function renderForensic(metrics) {
  const card = $("#forensicCard");
  const body = $("#forensicBody");
  if (!card || !body) return;
  body.innerHTML = "";
  if (!metrics?.length) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  const shown = metrics.filter((m) => m.value != null).slice(0, 12);
  shown.forEach((m) => {
    const ref = m.reference_value ?? m.risk_threshold ?? 1;
    const val = m.value ?? 0;
    const pct = Math.min(100, (val / (ref * 1.2 || 1)) * 100);
    const thrPct = m.risk_threshold != null ? Math.min(100, (m.risk_threshold / (ref * 1.2 || 1)) * 100) : null;
    const row = document.createElement("div");
    row.className = "metric-row";
    row.innerHTML = `
      <div class="metric-head">
        <span class="name">${m.name || m.region} · ${m.character_name || ""}</span>
        <span class="vals">${fmtPct(val)} / ref ${fmtPct(m.reference_value)}</span>
      </div>
      <div class="metric-track">
        <div class="metric-fill ${m.exceeded ? "warn" : "ok"}" data-width="${pct}%"></div>
        ${thrPct != null ? `<span class="metric-threshold" style="left:${thrPct}%"></span>` : ""}
      </div>`;
    body.appendChild(row);
  });
  animateBars(body);
}

export function renderArtistReport(report, opts = {}) {
  const locale = opts.locale || "zh";
  const en = locale === "en";
  const card = $("#artistCard");
  if (!card) return;
  if (!report) {
    card.hidden = true;
    const btn = $("#btnExportReport");
    if (btn) btn.disabled = true;
    return;
  }
  card.hidden = false;
  const btn = $("#btnExportReport");
  if (btn) btn.disabled = false;

  const summary = $("#artistSummary");
  if (summary) summary.textContent = report.summary_zh || "";

  const selective = $("#selectiveBanner");
  if (selective) {
    if (report.selective_explanation) {
      selective.hidden = false;
      selective.textContent = report.selective_explanation;
    } else {
      selective.hidden = true;
      selective.textContent = "";
    }
  }

  const queryImg = $("#artistQueryImg");
  const queryEmpty = $("#artistQueryEmpty");
  if (queryImg && queryEmpty) {
    if (report.query_highlight_b64) {
      queryImg.src = report.query_highlight_b64;
      queryImg.hidden = false;
      queryEmpty.hidden = true;
    } else {
      queryImg.hidden = true;
      queryEmpty.hidden = false;
    }
  }

  const ref = report.reference_gallery;
  const refImg = $("#artistRefImg");
  const refEmpty = $("#artistRefEmpty");
  const refMeta = $("#artistRefMeta");
  if (refImg && refEmpty) {
    if (ref?.thumbnail_b64) {
      refImg.src = ref.thumbnail_b64;
      refImg.hidden = false;
      refEmpty.hidden = true;
      if (refMeta) {
        const sim = ref.similarity != null ? fmtPct(ref.similarity) : "—";
        const label = en ? "nearest" : "最近邻";
        refMeta.textContent = `${ref.display_name || ref.character_name || "—"} · ${label} ${sim}`;
      }
    } else {
      refImg.hidden = true;
      refEmpty.hidden = false;
      if (refMeta) refMeta.textContent = "";
    }
  }

  const evidenceRoot = $("#regionEvidence");
  if (evidenceRoot) {
    evidenceRoot.innerHTML = "";
    const evidence = report.region_evidence || [];
    if (!evidence.length) {
      evidenceRoot.innerHTML = en
        ? '<p class="meta-line">No significant region hits</p>'
        : '<p class="meta-line">暂无显著部位命中</p>';
    } else {
      evidence.forEach((item) => {
        const div = document.createElement("div");
        div.className = "evidence-item" + (item.is_exceeded ? " exceeded" : "");
        const regionName = en
          ? (item.region || item.region_label_zh || "—")
          : (item.region_label_zh || item.region);
        const thumb = item.thumbnail_b64
          ? `<img src="${item.thumbnail_b64}" alt="${regionName}" />`
          : '<div class="thumb-empty" style="padding:8px">—</div>';
        div.innerHTML = `
          ${thumb}
          <div class="evidence-meta">
            <div class="name">${regionName}</div>
            <div class="sub">${item.display_name || item.character_name || "—"} · ${fmtPct(item.similarity)}</div>
          </div>`;
        evidenceRoot.appendChild(div);
      });
    }
  }

  const actionsRoot = $("#actionCards");
  if (actionsRoot) {
    actionsRoot.innerHTML = "";
    (report.actions || []).forEach((action) => {
      const div = document.createElement("div");
      div.className = `action-card ${action.priority || "medium"}`;
      const regionLabel = en
        ? (action.region || action.region_label_zh || "")
        : (action.region_label_zh || "");
      const region = regionLabel ? ` · ${regionLabel}` : "";
      div.innerHTML = `<span class="tag">${action.priority || "tip"}</span>${action.text || ""}${region ? `<span class="meta-line">${region}</span>` : ""}`;
      actionsRoot.appendChild(div);
    });
  }

  const softWrap = $("#softTipsWrap");
  const softList = $("#softTipsList");
  if (softWrap && softList) {
    softList.innerHTML = "";
    const tips = report.soft_tips || [];
    if (tips.length) {
      softWrap.hidden = false;
      tips.forEach((tip) => {
        const li = document.createElement("li");
        const regionName = en ? (tip.region || tip.region_label_zh) : (tip.region_label_zh || tip.region);
        const note = tip.note_zh || (en ? "for reference only" : "仅供参考");
        li.textContent = `${regionName} · ${tip.display_name || tip.character_name || "—"} (${fmtPct(tip.similarity)}) — ${note}`;
        softList.appendChild(li);
      });
    } else {
      softWrap.hidden = true;
    }
  }

  const oos = $("#outOfScopeList");
  if (oos) {
    oos.innerHTML = "";
    if (report.out_of_scope_guidance?.length) {
      oos.hidden = false;
      report.out_of_scope_guidance.forEach((line) => {
        const li = document.createElement("li");
        li.textContent = line;
        oos.appendChild(li);
      });
    } else {
      oos.hidden = true;
    }
  }
}

export const DISCLAIMER_ZH =
  "本结果为视觉相似度辅助提示，不构成法律意见或侵权认定。";

export const DISCLAIMER_EN =
  "This result is a visual-similarity assistive hint only; it is not legal advice or a determination of infringement.";
