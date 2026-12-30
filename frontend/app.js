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
  const radius = Math.max(3, Math.round(Math.min(canvas.width, canvas.height) * 0.018));

  landmarks.forEach((pt, idx) => {
    if (!Array.isArray(pt) || pt.length < 2) return;
    ctx.beginPath();
    ctx.arc(pt[0], pt[1], radius, 0, Math.PI * 2);
    ctx.fillStyle = unreliable.has(idx) ? "#ef4444" : "#22c55e";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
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

    // .photo-frame hugs the exact rendered <img> bounds so canvas coordinates align 1:1.
    const frame = document.createElement("div");
    frame.className = "photo-frame";

    const canvas = document.createElement("canvas");
    canvas.width = photo.width || 320;
    canvas.height = photo.height || 240;

    if (
      typeof photo.thumbnail_data_url === "string" &&
      (photo.thumbnail_data_url.startsWith("data:image/") ||
        photo.thumbnail_data_url.startsWith("blob:"))
    ) {
      const img = document.createElement("img");
      img.alt = `Case photograph (${photo.view_label || "Unknown"})`;
      img.addEventListener("load", () => {
        if (img.naturalWidth > 0 && img.naturalHeight > 0) {
          canvas.width = img.naturalWidth;
          canvas.height = img.naturalHeight;
        }
        drawLandmarksOverlay(canvas, photo.landmarks, photo.unreliable_landmarks);
      });
      img.src = photo.thumbnail_data_url;
      frame.appendChild(img);
    } else {
      drawLandmarksOverlay(canvas, photo.landmarks, photo.unreliable_landmarks);
    }

    canvas.style.visibility = showLandmarks ? "visible" : "hidden";
    frame.appendChild(canvas);
    stage.appendChild(frame);
    card.appendChild(stage);

    const meta = document.createElement("div");
    meta.className = "photo-meta";

    const title = document.createElement("div");
    title.textContent = `${photo.view_label || "Unknown"} — ${photo.image_uuid || ""}`;
    meta.appendChild(title);

    const q = photo.quality || {};
    const badges = document.createElement("div");
    badges.className = "badge-row";
    if (q.blur) badges.appendChild(makeBadge("Blur", q.blur.rating || "Poor"));
    if (q.lighting) badges.appendChild(makeBadge("Light", q.lighting.rating || "Poor"));
    if (q.contrast) badges.appendChild(makeBadge("Contrast", q.contrast.rating || "Poor"));
    meta.appendChild(badges);

    card.appendChild(meta);
    gallery.appendChild(card);
  }
}

function makeSyntheticFaceDataUrl(width, height, bgColor, profileShift) {
  const off = document.createElement("canvas");
  off.width = width;
  off.height = height;
  const ctx = off.getContext("2d");

  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, width, height);

  const cx = width * 0.5 + profileShift;
  const cy = height * 0.5;
  ctx.fillStyle = "#e2c7b0";
  ctx.beginPath();
  ctx.ellipse(cx, cy, width * 0.24, height * 0.34, 0, 0, Math.PI * 2);
  ctx.fill();

  // Simple eye & nose guides so overlay alignment is immediately visible.
  ctx.fillStyle = "#1e293b";
  ctx.beginPath();
  ctx.arc(width * 0.4 + profileShift * 0.6, height * 0.42, 4, 0, Math.PI * 2);
  ctx.arc(width * 0.6 + profileShift * 0.6, height * 0.42, 4, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, height * 0.44);
  ctx.lineTo(cx, height * 0.56);
  ctx.stroke();

  return off.toDataURL("image/png");
}

function handleLoadDemo() {
  const msg = document.getElementById("gallery-message");
  const frontalW = 320;
  const frontalH = 240;
  const profileW = 180;
  const profileH = 240;

  renderGallery([
    {
      image_uuid: "demo-frontal-0001",
      view_label: "Frontal",
      width: frontalW,
      height: frontalH,
      thumbnail_data_url: makeSyntheticFaceDataUrl(frontalW, frontalH, "#334155", 0),
      landmarks: [
        [128, 101], // left eye
        [192, 101], // right eye
        [160, 134], // nose tip
        [142, 165], // mouth left
        [178, 165], // mouth right
      ],
      unreliable_landmarks: [],
      quality: {
        blur: { rating: "Good" },
        lighting: { rating: "Good" },
        contrast: { rating: "Good" },
      },
    },
    {
      image_uuid: "demo-profile-0002",
      view_label: "Left_Profile",
      width: profileW,
      height: profileH,
      thumbnail_data_url: makeSyntheticFaceDataUrl(profileW, profileH, "#1e293b", -10),
      landmarks: [
        [62, 101],  // visible eye
        [98, 101],  // occluded/unreliable far eye
        [80, 134],  // nose tip
        [68, 165],  // mouth corner
      ],
      unreliable_landmarks: [1],
      quality: {
        blur: { rating: "Fair" },
        lighting: { rating: "Good" },
        contrast: { rating: "Poor" },
      },
    },
  ]);

  msg.textContent =
    "Showing synthetic demo images (no real photos). Check that green/red dots sit directly on the eye, nose, and mouth guides for both landscape and portrait frames.";
}

async function handleLoadCase(event) {
  event.preventDefault();
  const caseId = document.getElementById("case-uuid").value.trim();
  const personId = document.getElementById("person-uuid").value.trim();
  const msg = document.getElementById("gallery-message");

  if (!caseId) {
    msg.textContent = "Enter a Case UUID first (or click Load Synthetic Demo).";
    return;
  }

  activeCaseUuid = caseId;
  const query = personId ? `?person_uuid=${encodeURIComponent(personId)}` : "";
  msg.textContent = "Fetching case photos from local FastAPI server…";

  try {
    const resp = await fetch(
      `${API_BASE}/api/cases/${encodeURIComponent(caseId)}/photos${query}`,
      { credentials: "same-origin" }
    );
    if (!resp.ok) {
      msg.textContent = `Could not load case photos (HTTP ${resp.status}).`;
      return;
    }
    const data = await resp.json();
    renderGallery(data.photos || []);
    document.getElementById("btn-export-pdf").disabled = false;
    msg.textContent = `Loaded ${(data.photos || []).length} photograph(s) for case ${caseId}.`;
  } catch (_err) {
    msg.textContent =
      "Local FastAPI server not reachable at http://127.0.0.1:8000 (use Load Synthetic Demo or Local Preview for offline testing).";
  }
}

function handleLocalPreview(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  renderGallery([
    {
      image_uuid: `local-preview (${file.name})`,
      view_label: "Unknown",
      thumbnail_data_url: url,
      landmarks: [],
      unreliable_landmarks: [],
      quality: {},
    },
  ]);
  document.getElementById("gallery-message").textContent =
    "Previewing local file in browser only (not uploaded).";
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
    activeCaseUuid = data.default_case_uuid || activeCaseUuid;
    if (activeCaseUuid) {
      document.getElementById("case-uuid").value = activeCaseUuid;
    }
  } catch (_err) {
    msg.textContent = "Local FastAPI server not reachable at http://127.0.0.1:8000.";
  }
}

function handleToggleLandmarks(event) {
  showLandmarks = Boolean(event.target.checked);
  const canvases = document.querySelectorAll(".photo-frame canvas");
  canvases.forEach((canvas) => {
    canvas.style.visibility = showLandmarks ? "visible" : "hidden";
  });
}

function handleExportPdf() {
  if (!activeCaseUuid) {
    document.getElementById("gallery-message").textContent = "Select a Case UUID before exporting PDF.";
    return;
  }
  window.location.href = `${API_BASE}/api/cases/${encodeURIComponent(activeCaseUuid)}/report.pdf`;
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("login-form").addEventListener("submit", handleLogin);
  document.getElementById("case-form").addEventListener("submit", handleLoadCase);
  document.getElementById("btn-load-demo").addEventListener("click", handleLoadDemo);
  document.getElementById("local-file-input").addEventListener("change", handleLocalPreview);
  document.getElementById("toggle-landmarks").addEventListener("change", handleToggleLandmarks);
  document.getElementById("btn-export-pdf").addEventListener("click", handleExportPdf);
});

// Expose safe renderer for integration testing / local FastAPI wiring.
window.ForensicUI = Object.freeze({ API_BASE, renderGallery });
