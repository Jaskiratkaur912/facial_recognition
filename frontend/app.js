"use strict";

// Loopback-only FastAPI base URL (FR-01). Never point this at an unencrypted remote host.
const API_BASE = "http://127.0.0.1:8000";

let activeCaseUuid = null;
let showLandmarks = true;

function badgeClass(rating) {
  if (rating === "Good") return "badge badge-good";
  if (rating === "Fair") return "badge badge-fair";
  return "badge badge-poor";
}

function makeBadge(label, rating) {
  const span = document.createElement("span");
  span.className = badgeClass(rating);
  span.textContent = `${label}: ${rating}`;
  return span;
}

function drawLandmarksOverlay(canvas, landmarks, unreliableIndices) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!showLandmarks || !Array.isArray(landmarks)) return;

  const unreliable = new Set(Array.isArray(unreliableIndices) ? unreliableIndices : []);
  landmarks.forEach((pt, idx) => {
    if (!Array.isArray(pt) || pt.length < 2) return;
    ctx.beginPath();
    ctx.arc(pt[0], pt[1], 3, 0, Math.PI * 2);
    ctx.fillStyle = unreliable.has(idx) ? "#ef4444" : "#22c55e";
    ctx.fill();
  });
}

function renderGallery(photos) {
  const gallery = document.getElementById("gallery");
  gallery.replaceChildren();

  if (!Array.isArray(photos) || photos.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No photographs available for this case.";
    gallery.appendChild(empty);
    return;
  }

  for (const photo of photos) {
    const card = document.createElement("article");
    card.className = "photo-card";

    const stage = document.createElement("div");
    stage.className = "photo-stage";

    if (typeof photo.thumbnail_data_url === "string" && photo.thumbnail_data_url.startsWith("data:image/")) {
      const img = document.createElement("img");
      img.alt = `Case photograph (${photo.view_label || "Unknown"})`;
      img.src = photo.thumbnail_data_url;
      stage.appendChild(img);
    }

    const canvas = document.createElement("canvas");
    canvas.width = photo.width || 320;
    canvas.height = photo.height || 240;
    drawLandmarksOverlay(canvas, photo.landmarks, photo.unreliable_landmarks);
    stage.appendChild(canvas);
    card.appendChild(stage);

    const meta = document.createElement("div");
    meta.className = "photo-meta";

    const title = document.createElement("div");
    title.textContent = `${photo.view_label || "Unknown"} — ${photo.image_uuid || ""}`;
    meta.appendChild(title);

    const q = photo.quality || {};
    const badges = document.createElement("div");
    badges.style.marginTop = "0.4rem";
    if (q.blur) badges.appendChild(makeBadge("Blur", q.blur.rating || "Poor"));
    if (q.lighting) badges.appendChild(makeBadge("Light", q.lighting.rating || "Poor"));
    if (q.contrast) badges.appendChild(makeBadge("Contrast", q.contrast.rating || "Poor"));
    meta.appendChild(badges);

    card.appendChild(meta);
    gallery.appendChild(card);
  }
}

async function handleLogin(event) {
  event.preventDefault();
  const userId = document.getElementById("user-id").value.trim();
  const password = document.getElementById("password").value;
  const msg = document.getElementById("login-message");
  const status = document.getElementById("auth-status");

  msg.textContent = "Connecting to local API…";
  try {
    const resp = await fetch(`${API_BASE}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({ user_id: userId, password }),
    });
    if (!resp.ok) {
      msg.textContent = `Sign-in failed (HTTP ${resp.status}).`;
      return;
    }
    const data = await resp.json();
    status.textContent = `Signed in: ${data.user_id || userId}`;
    msg.textContent = "Authenticated.";
    document.getElementById("btn-export-pdf").disabled = false;
    activeCaseUuid = data.default_case_uuid || null;
  } catch (_err) {
    msg.textContent = "Local FastAPI server not reachable at http://127.0.0.1:8000.";
  }
}

function handleToggleLandmarks(event) {
  showLandmarks = Boolean(event.target.checked);
  const canvases = document.querySelectorAll(".photo-stage canvas");
  canvases.forEach((canvas) => {
    canvas.style.visibility = showLandmarks ? "visible" : "hidden";
  });
}

function handleExportPdf() {
  if (!activeCaseUuid) {
    document.getElementById("login-message").textContent = "Select a case before exporting PDF.";
    return;
  }
  window.location.href = `${API_BASE}/api/cases/${encodeURIComponent(activeCaseUuid)}/report.pdf`;
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("login-form").addEventListener("submit", handleLogin);
  document.getElementById("toggle-landmarks").addEventListener("change", handleToggleLandmarks);
  document.getElementById("btn-export-pdf").addEventListener("click", handleExportPdf);
});

// Expose safe renderer for integration testing / local FastAPI wiring.
window.ForensicUI = Object.freeze({ API_BASE, renderGallery });
