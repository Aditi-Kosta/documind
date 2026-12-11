/* Small, dependency-free interactions. Everything else is server-rendered. */
(function () {
  "use strict";

  const root = document.documentElement;

  // -- theme --------------------------------------------------------------
  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    const toggle = document.querySelector("[data-theme-toggle]");
    if (toggle) {
      const next = theme === "dark" ? "light" : "dark";
      toggle.setAttribute("aria-label", "Switch to " + next + " theme");
      toggle.setAttribute("title", "Switch to " + next + " theme");
    }
  }

  const savedTheme = (() => {
    try {
      return localStorage.getItem("documind-theme");
    } catch (e) {
      return null;
    }
  })();
  applyTheme(savedTheme === "dark" ? "dark" : "light");

  const themeToggle = document.querySelector("[data-theme-toggle]");
  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try {
        localStorage.setItem("documind-theme", next);
      } catch (e) {}
    });
  }

  // -- sidebar ------------------------------------------------------------
  const sidebar = document.querySelector("[data-sidebar]");
  const scrim = document.querySelector(".sidebar-scrim");
  function setSidebar(open) {
    if (!sidebar) return;
    sidebar.classList.toggle("open", open);
    if (scrim) scrim.hidden = !open;
  }
  document.querySelectorAll("[data-sidebar-open]").forEach((el) => {
    el.addEventListener("click", () => setSidebar(true));
  });
  document.querySelectorAll("[data-sidebar-close]").forEach((el) => {
    el.addEventListener("click", () => setSidebar(false));
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setSidebar(false);
  });

  // -- keyboard shortcuts -------------------------------------------------
  const search = document.querySelector("[data-global-search]");
  document.addEventListener("keydown", (event) => {
    const typing =
      event.target &&
      (event.target.tagName === "INPUT" ||
        event.target.tagName === "TEXTAREA" ||
        event.target.isContentEditable);
    if (typing) return;

    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (search) search.focus();
      return;
    }

    if (event.key === "/" && search) {
      event.preventDefault();
      search.focus();
      return;
    }

    // PDF page navigation with the arrow keys.
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      const label = event.key === "ArrowLeft" ? "Previous page" : "Next page";
      const link = document.querySelector('.pdf-pager a[aria-label="' + label + '"]');
      if (link) {
        event.preventDefault();
        window.location.href = link.href;
      }
    }
  });

  // -- upload -------------------------------------------------------------
  const dropzone = document.getElementById("dropzone");
  const input = document.getElementById("file-input");
  const form = document.getElementById("upload-form");

  function describeFiles(files) {
    if (!dropzone || !files || files.length === 0) return;
    const names = Array.from(files).map((f) => f.name);
    let label = dropzone.querySelector(".selected");
    if (!label) {
      label = document.createElement("span");
      label.className = "selected";
      dropzone.appendChild(label);
    }
    label.textContent = names.length === 1 ? names[0] : names.length + " files selected";
  }

  if (input) input.addEventListener("change", () => describeFiles(input.files));

  if (dropzone && input) {
    ["dragenter", "dragover"].forEach((event) => {
      dropzone.addEventListener(event, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((event) => {
      dropzone.addEventListener(event, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (!files || files.length === 0) return;
      input.files = files;
      describeFiles(files);
      if (form) form.requestSubmit();
    });
  }

  document.body.addEventListener("htmx:afterRequest", (event) => {
    const el = event.detail.elt;
    if (el && el.id === "upload-form" && event.detail.successful && input) {
      input.value = "";
      const label = dropzone && dropzone.querySelector(".selected");
      if (label) label.remove();
    }
  });

  document.body.addEventListener("htmx:afterSwap", (event) => {
    const target = event.detail.target;
    if (target && target.id === "messages") {
      window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
      const field = document.querySelector(".ask-form input[name='question']");
      if (field) field.focus();
    }
  });

  // -- PDF viewer ---------------------------------------------------------
  const pdfViewer = document.querySelector("[data-pdf-viewer]");
  if (pdfViewer) {
    const stage = pdfViewer;
    const page = pdfViewer.querySelector("[data-pdf-page]");
    const image = pdfViewer.querySelector("[data-pdf-image]");
    const label = pdfViewer.querySelector("[data-pdf-zoom-label]");
    const steps = [0.55, 0.7, 0.85, 1, 1.15, 1.35, 1.6, 1.9];
    let step = 3;

    function setZoom(index) {
      step = Math.max(0, Math.min(steps.length - 1, index));
      if (page) page.style.width = Math.round(steps[step] * 100) + "%";
      if (label) label.textContent = Math.round(steps[step] * 100) + "%";
    }

    if (image) {
      const ready = () => stage.classList.add("is-ready");
      if (image.complete && image.naturalWidth) {
        ready();
      } else {
        image.addEventListener("load", ready, { once: true });
        image.addEventListener("error", ready, { once: true });
      }
    }

    document.querySelectorAll("[data-pdf-zoom]").forEach((button) => {
      button.addEventListener("click", () => {
        const action = button.getAttribute("data-pdf-zoom");
        if (action === "in") setZoom(step + 1);
        else if (action === "out") setZoom(step - 1);
        else setZoom(3);
      });
    });
  }

  // -- text/source viewer -------------------------------------------------
  const sourceView = document.querySelector("[data-source-view]");
  if (sourceView) {
    const targetLine = sourceView.getAttribute("data-target-line");
    let target = null;
    if (targetLine) {
      target = sourceView.querySelector("#L" + CSS.escape(targetLine));
    }
    if (!target) target = sourceView.querySelector(".source-line.is-target");
    if (!target) target = sourceView.querySelector("mark");
    if (target) {
      requestAnimationFrame(() => {
        const targetTop = target.offsetTop - sourceView.offsetTop;
        const top = targetTop - sourceView.clientHeight / 2 + target.clientHeight / 2;
        sourceView.scrollTop = Math.max(0, top);
      });
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    const messages = document.getElementById("messages");
    if (messages && messages.children.length > 2) {
      window.scrollTo({ top: document.body.scrollHeight });
    }
  });
})();
