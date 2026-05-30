/**
 * PneumoScan AI — Frontend Logic
 * Auth, drag-and-drop uploads, Grad-CAM, PDF reports, sample gallery, dashboard.
 */
(function() {
  "use strict";

  // ── DOM refs ──
  var uploadArea     = document.getElementById("upload-area");
  var fileInput      = document.getElementById("file-input");
  var analysisPanel  = document.getElementById("analysis-panel");
  var previewImg     = document.getElementById("preview-img");
  var resultLoading  = document.getElementById("result-loading");
  var resultContent  = document.getElementById("result-content");
  var resultIconWrap = document.getElementById("result-icon-wrapper");
  var resultLabel    = document.getElementById("result-label");
  var resultSubtitle = document.getElementById("result-subtitle");
  var gaugeValue     = document.getElementById("gauge-value");
  var gaugeFill      = document.getElementById("gauge-fill");
  var metaRaw        = document.getElementById("meta-raw");
  var metaThreshold  = document.getElementById("meta-threshold");
  var demoBadge      = document.getElementById("demo-badge");
  var btnReset       = document.getElementById("btn-reset");
  var btnMedical     = document.getElementById("btn-medical");
  var btnStandard    = document.getElementById("btn-standard");
  var heatmapSection = document.getElementById("heatmap-section");
  var heatmapImg     = document.getElementById("heatmap-img");
  var confidenceFill = document.getElementById("confidence-fill");
  var btnDownload    = document.getElementById("btn-download-report");
  var sampleThumbs   = document.getElementById("sample-thumbs");

  // Auth DOM
  var authModal      = document.getElementById("auth-modal");
  var btnShowLogin   = document.getElementById("btn-show-login");
  var modalClose     = document.getElementById("modal-close");
  var tabLogin       = document.getElementById("tab-login");
  var tabRegister    = document.getElementById("tab-register");
  var formLogin      = document.getElementById("form-login");
  var formRegister   = document.getElementById("form-register");
  var loginError     = document.getElementById("login-error");
  var regError       = document.getElementById("reg-error");
  var authLoggedOut  = document.getElementById("auth-logged-out");
  var authLoggedIn   = document.getElementById("auth-logged-in");
  var userInitial    = document.getElementById("user-initial");
  var btnLogout      = document.getElementById("btn-logout");
  var btnDashboard   = document.getElementById("btn-dashboard");
  var navHomeLink    = document.getElementById("nav-home-link");

  // Views
  var viewMain       = document.getElementById("view-main");
  var viewDashboard  = document.getElementById("view-dashboard");
  var dashboardGrid  = document.getElementById("dashboard-grid");
  var dashboardEmpty = document.getElementById("dashboard-empty");

  var CIRCUMFERENCE = 2 * Math.PI * 52;
  var currentThreshold = "medical";
  var currentUser = null;
  var lastPredictionId = null;

  // ── Init ──
  checkAuth();
  loadSamples();

  // ── Threshold toggle ──
  btnMedical.addEventListener("click", function() { setThreshold("medical"); });
  btnStandard.addEventListener("click", function() { setThreshold("standard"); });

  function setThreshold(mode) {
    currentThreshold = mode;
    btnMedical.classList.toggle("active", mode === "medical");
    btnStandard.classList.toggle("active", mode === "standard");
  }

  // ── Upload events ──
  uploadArea.addEventListener("click", function() { fileInput.click(); });
  uploadArea.addEventListener("dragover", function(e) { e.preventDefault(); uploadArea.classList.add("dragover"); });
  uploadArea.addEventListener("dragleave", function() { uploadArea.classList.remove("dragover"); });
  uploadArea.addEventListener("drop", function(e) {
    e.preventDefault();
    uploadArea.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", function() {
    if (fileInput.files.length) handleFile(fileInput.files[0]);
  });

  // ── Reset ──
  btnReset.addEventListener("click", function() {
    analysisPanel.classList.add("hidden");
    uploadArea.classList.remove("hidden");
    document.getElementById("sample-gallery").classList.remove("hidden");
    resultContent.classList.add("hidden");
    resultLoading.classList.remove("hidden");
    heatmapSection.classList.add("hidden");
    fileInput.value = "";
    lastPredictionId = null;
  });

  // ── Handle file ──
  function handleFile(file) {
    var validTypes = ["image/jpeg", "image/png"];
    if (validTypes.indexOf(file.type) === -1) {
      alert("Please upload a JPEG or PNG image.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      alert("File is too large. Maximum 10 MB.");
      return;
    }
    var url = URL.createObjectURL(file);
    previewImg.src = url;
    previewImg.onload = function() { URL.revokeObjectURL(url); };
    uploadArea.classList.add("hidden");
    document.getElementById("sample-gallery").classList.add("hidden");
    analysisPanel.classList.remove("hidden");
    resultLoading.classList.remove("hidden");
    resultContent.classList.add("hidden");
    heatmapSection.classList.add("hidden");
    sendPrediction(file);
  }

  // ── Predict ──
  function sendPrediction(file) {
    var formData = new FormData();
    formData.append("file", file);
    formData.append("threshold", currentThreshold);
    fetch("/predict", { method: "POST", body: formData, credentials: "include" })
      .then(function(res) {
        if (!res.ok) {
          return res.json().catch(function() { return {}; }).then(function(err) {
            throw new Error(err.error || "Server error (" + res.status + ")");
          });
        }
        return res.json();
      })
      .then(function(data) {
        renderResult(data);
      })
      .catch(function(err) {
        resultLoading.classList.add("hidden");
        resultContent.classList.remove("hidden");
        resultLabel.textContent = "Error";
        resultLabel.className = "result-label";
        resultSubtitle.textContent = err.message;
        resultIconWrap.className = "result-icon-wrapper";
        resultIconWrap.innerHTML = "\u26a0\ufe0f";
        gaugeValue.textContent = "\u2014";
        gaugeFill.style.strokeDashoffset = CIRCUMFERENCE;
      });
  }

  // ── Render result ──
  function renderResult(data) {
    var isPneumonia = data.label === "PNEUMONIA";
    resultLoading.classList.add("hidden");
    resultContent.classList.remove("hidden");

    resultIconWrap.className = "result-icon-wrapper " + (isPneumonia ? "is-pneumonia" : "is-normal");
    if (isPneumonia) {
      resultIconWrap.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="32" height="32"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>';
    } else {
      resultIconWrap.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="32" height="32"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>';
    }

    resultLabel.textContent = data.label;
    resultLabel.className = "result-label " + (isPneumonia ? "is-pneumonia" : "is-normal");
    resultSubtitle.textContent = isPneumonia ? "Pneumonia indicators detected in the X-ray." : "No pneumonia indicators detected.";

    // Confidence bar
    var rawPct = data.raw_score * 100;
    confidenceFill.style.width = rawPct + "%";
    confidenceFill.style.background = isPneumonia ? "var(--clr-danger)" : "var(--clr-success)";

    // Gauge
    var pct = data.confidence;
    var offset = CIRCUMFERENCE - (pct / 100) * CIRCUMFERENCE;
    gaugeFill.style.stroke = isPneumonia ? "var(--clr-danger)" : "var(--clr-success)";
    gaugeFill.style.strokeDashoffset = CIRCUMFERENCE;
    requestAnimationFrame(function() {
      requestAnimationFrame(function() {
        gaugeFill.style.strokeDashoffset = offset;
      });
    });
    animateCounter(gaugeValue, 0, pct, 1000);

    metaRaw.textContent = data.raw_score;
    metaThreshold.textContent = data.threshold;
    demoBadge.classList.toggle("hidden", !data.demo_mode);

    // Heatmap
    if (data.heatmap) {
      heatmapImg.src = "data:image/png;base64," + data.heatmap;
      heatmapSection.classList.remove("hidden");
    }

    // PDF button
    lastPredictionId = data.prediction_id;
    if (lastPredictionId && currentUser) {
      btnDownload.classList.remove("hidden");
    } else {
      btnDownload.classList.add("hidden");
    }
  }

  // ── PDF download ──
  btnDownload.addEventListener("click", function() {
    if (!lastPredictionId) return;
    fetch("/report/" + lastPredictionId, { credentials: "include" })
      .then(function(res) {
        if (!res.ok) throw new Error("Failed to generate report");
        return res.blob();
      })
      .then(function(blob) {
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = "PneumoScan_Report_" + lastPredictionId + ".pdf";
        a.click();
        URL.revokeObjectURL(url);
      })
      .catch(function(e) { alert("Error downloading report: " + e.message); });
  });

  // ── Counter animation ──
  function animateCounter(el, from, to, duration) {
    var start = performance.now();
    function tick(now) {
      var t = Math.min((now - start) / duration, 1);
      el.textContent = (from + (to - from) * easeOut(t)).toFixed(1);
      if (t < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }
  function easeOut(t) { return 1 - Math.pow(1 - t, 3); }

  // ═══════════════════════════════════════════════════════════
  // AUTH
  // ═══════════════════════════════════════════════════════════

  btnShowLogin.addEventListener("click", function() {
    authModal.classList.remove("hidden");
  });

  modalClose.addEventListener("click", function() {
    authModal.classList.add("hidden");
  });

  authModal.addEventListener("click", function(e) {
    if (e.target === authModal) authModal.classList.add("hidden");
  });

  tabLogin.addEventListener("click", function() {
    tabLogin.classList.add("active");
    tabRegister.classList.remove("active");
    formLogin.classList.remove("hidden");
    formRegister.classList.add("hidden");
  });

  tabRegister.addEventListener("click", function() {
    tabRegister.classList.add("active");
    tabLogin.classList.remove("active");
    formRegister.classList.remove("hidden");
    formLogin.classList.add("hidden");
  });

  formLogin.addEventListener("submit", function(e) {
    e.preventDefault();
    loginError.classList.add("hidden");
    var email = document.getElementById("login-email").value;
    var password = document.getElementById("login-password").value;
    fetch("/auth/login", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({email: email, password: password}),
      credentials: "include"
    })
    .then(function(res) { return res.json().then(function(data) { return {ok: res.ok, data: data}; }); })
    .then(function(result) {
      if (!result.ok) {
        loginError.textContent = result.data.error;
        loginError.classList.remove("hidden");
        return;
      }
      currentUser = result.data.user;
      updateAuthUI();
      authModal.classList.add("hidden");
      formLogin.reset();
    })
    .catch(function() {
      loginError.textContent = "Network error";
      loginError.classList.remove("hidden");
    });
  });

  formRegister.addEventListener("submit", function(e) {
    e.preventDefault();
    regError.classList.add("hidden");
    var name = document.getElementById("reg-name").value;
    var email = document.getElementById("reg-email").value;
    var password = document.getElementById("reg-password").value;
    fetch("/auth/register", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: name, email: email, password: password}),
      credentials: "include"
    })
    .then(function(res) { return res.json().then(function(data) { return {ok: res.ok, data: data}; }); })
    .then(function(result) {
      if (!result.ok) {
        regError.textContent = result.data.error;
        regError.classList.remove("hidden");
        return;
      }
      currentUser = result.data.user;
      updateAuthUI();
      authModal.classList.add("hidden");
      formRegister.reset();
    })
    .catch(function() {
      regError.textContent = "Network error";
      regError.classList.remove("hidden");
    });
  });

  btnLogout.addEventListener("click", function() {
    fetch("/auth/logout", { method: "POST", credentials: "include" })
      .then(function() {
        currentUser = null;
        updateAuthUI();
        showView("main");
      });
  });

  function checkAuth() {
    fetch("/auth/me", { credentials: "include" })
      .then(function(res) { return res.json(); })
      .then(function(data) {
        currentUser = data.user;
        updateAuthUI();
      })
      .catch(function() {});
  }

  function updateAuthUI() {
    if (currentUser) {
      authLoggedOut.classList.add("hidden");
      authLoggedIn.classList.remove("hidden");
      userInitial.textContent = currentUser.name.charAt(0).toUpperCase();
    } else {
      authLoggedOut.classList.remove("hidden");
      authLoggedIn.classList.add("hidden");
    }
  }

  // ═══════════════════════════════════════════════════════════
  // NAVIGATION
  // ═══════════════════════════════════════════════════════════

  btnDashboard.addEventListener("click", function() { showView("dashboard"); });
  navHomeLink.addEventListener("click", function(e) { e.preventDefault(); showView("main"); });
  var dashAnalyzeLink = document.getElementById("dash-analyze-link");
  if (dashAnalyzeLink) {
    dashAnalyzeLink.addEventListener("click", function(e) { e.preventDefault(); showView("main"); });
  }

  function showView(view) {
    if (view === "dashboard") {
      viewMain.classList.add("hidden");
      viewDashboard.classList.remove("hidden");
      document.getElementById("footer").classList.add("hidden");
      loadHistory();
    } else {
      viewDashboard.classList.add("hidden");
      viewMain.classList.remove("hidden");
      document.getElementById("footer").classList.remove("hidden");
    }
    window.scrollTo(0, 0);
  }

  // ═══════════════════════════════════════════════════════════
  // DASHBOARD / HISTORY
  // ═══════════════════════════════════════════════════════════

  function loadHistory() {
    if (!currentUser) return;
    fetch("/history", { credentials: "include" })
      .then(function(res) { return res.json(); })
      .then(function(data) { renderDashboard(data.predictions || []); })
      .catch(function() { dashboardGrid.innerHTML = "<p>Failed to load history.</p>"; });
  }

  function renderDashboard(preds) {
    dashboardGrid.innerHTML = "";
    if (preds.length === 0) {
      dashboardEmpty.classList.remove("hidden");
      return;
    }
    dashboardEmpty.classList.add("hidden");
    preds.forEach(function(p) {
      var isPneu = p.label === "PNEUMONIA";
      var card = document.createElement("div");
      card.className = "dash-card";
      var thumbSrc = p.image_path ? "/uploads/" + p.image_path : "";
      var date = new Date(p.created).toLocaleDateString("en-US", {month:"short", day:"numeric", year:"numeric", hour:"2-digit", minute:"2-digit"});
      card.innerHTML =
        '<div class="dash-thumb">' + (thumbSrc ? '<img src="' + thumbSrc + '" alt="X-ray"/>' : "") + '</div>' +
        '<div class="dash-info">' +
          '<span class="dash-label ' + (isPneu ? "is-pneumonia" : "is-normal") + '">' + p.label + '</span>' +
          '<span class="dash-conf">Confidence: ' + p.confidence + '% | Score: ' + p.raw_score + '</span>' +
          '<span class="dash-date">' + date + '</span>' +
          '<div class="dash-actions">' +
            '<button class="dash-btn dash-btn-pdf" data-id="' + p.id + '">📄 PDF</button>' +
            '<button class="dash-btn dash-btn-del" data-id="' + p.id + '">🗑️ Delete</button>' +
          '</div>' +
        '</div>';
      card.querySelector(".dash-btn-pdf").addEventListener("click", function() { downloadReport(p.id); });
      card.querySelector(".dash-btn-del").addEventListener("click", function() { deletePred(p.id); });
      dashboardGrid.appendChild(card);
    });
  }

  function downloadReport(id) {
    fetch("/report/" + id, { credentials: "include" })
      .then(function(res) {
        if (!res.ok) throw new Error("Failed");
        return res.blob();
      })
      .then(function(blob) {
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = "PneumoScan_Report_" + id + ".pdf";
        a.click();
        URL.revokeObjectURL(url);
      })
      .catch(function(e) { alert("Error: " + e.message); });
  }

  function deletePred(id) {
    if (!confirm("Delete this prediction?")) return;
    fetch("/history/" + id, { method: "DELETE", credentials: "include" })
      .then(function() { loadHistory(); })
      .catch(function(e) { alert("Error: " + e.message); });
  }

  // ═══════════════════════════════════════════════════════════
  // SAMPLE GALLERY
  // ═══════════════════════════════════════════════════════════

  function loadSamples() {
    fetch("/samples")
      .then(function(res) { return res.json(); })
      .then(function(data) {
        if (!data.samples || data.samples.length === 0) {
          document.getElementById("sample-gallery").classList.add("hidden");
          return;
        }
        sampleThumbs.innerHTML = "";
        data.samples.forEach(function(s) {
          var thumb = document.createElement("div");
          thumb.className = "sample-thumb";
          thumb.innerHTML = '<img src="' + s.url + '" alt="' + s.label + ' sample"/><span class="sample-thumb-label">' + s.label + '</span>';
          thumb.addEventListener("click", function() { loadSampleImage(s.url); });
          sampleThumbs.appendChild(thumb);
        });
      })
      .catch(function() {
        document.getElementById("sample-gallery").classList.add("hidden");
      });
  }

  function loadSampleImage(url) {
    fetch(url)
      .then(function(res) { return res.blob(); })
      .then(function(blob) {
        var file = new File([blob], "sample.png", { type: blob.type });
        handleFile(file);
      })
      .catch(function() { alert("Failed to load sample"); });
  }

})();
