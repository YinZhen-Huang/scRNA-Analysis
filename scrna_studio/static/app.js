document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("input[type='file']").forEach((fileInput) => {
    const fileLabel = document.querySelector(`[data-file-label][for="${fileInput.id}"]`);
    const defaultText = fileLabel ? fileLabel.textContent : "";
    if (!fileLabel) {
      return;
    }
    fileInput.addEventListener("change", () => {
      const nextName = fileInput.files && fileInput.files.length ? fileInput.files[0].name : defaultText;
      fileLabel.textContent = nextName;
      fileInput.closest(".upload-dropzone")?.classList.toggle("has-file", Boolean(fileInput.files && fileInput.files.length));
    });
  });

  document.querySelectorAll(".upload-dropzone").forEach((dropzone) => {
    ["dragenter", "dragover"].forEach((eventName) => {
      dropzone.addEventListener(eventName, () => dropzone.classList.add("is-dragging"));
    });
    ["dragleave", "drop"].forEach((eventName) => {
      dropzone.addEventListener(eventName, () => dropzone.classList.remove("is-dragging"));
    });
  });

  document.querySelectorAll("[data-preset-values]").forEach((button) => {
    button.addEventListener("click", () => {
      const targetId = button.getAttribute("data-preset-target");
      const form = targetId ? document.getElementById(targetId) : null;
      if (!form) {
        return;
      }
      let values = {};
      try {
        values = JSON.parse(button.getAttribute("data-preset-values") || "{}");
      } catch {
        values = {};
      }
      Object.entries(values).forEach(([name, value]) => {
        const field = form.elements[name];
        if (!field) {
          return;
        }
        field.value = value;
        field.dispatchEvent(new Event("change", { bubbles: true }));
      });
      document
        .querySelectorAll(`[data-preset-target="${targetId}"]`)
        .forEach((item) => item.classList.toggle("is-active", item === button));
      form.classList.add("preset-applied");
      window.setTimeout(() => form.classList.remove("preset-applied"), 900);
      form.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  const galleryCards = Array.from(document.querySelectorAll("[data-gallery-card]"));
  const gallerySearch = document.querySelector("[data-gallery-search]");
  const galleryButtons = Array.from(document.querySelectorAll("[data-gallery-filter]"));
  let galleryFilter = "";

  const applyGalleryFilter = () => {
    const query = String(gallerySearch?.value || "").trim().toLowerCase();
    galleryCards.forEach((card) => {
      const text = String(card.getAttribute("data-gallery-text") || "");
      const matchedFilter = !galleryFilter || text.includes(galleryFilter);
      const matchedQuery = !query || text.includes(query);
      card.hidden = !(matchedFilter && matchedQuery);
    });
  };

  galleryButtons.forEach((button) => {
    button.addEventListener("click", () => {
      galleryFilter = String(button.getAttribute("data-gallery-filter") || "").toLowerCase();
      galleryButtons.forEach((item) => item.classList.toggle("is-active", item === button));
      applyGalleryFilter();
    });
  });

  if (gallerySearch) {
    gallerySearch.addEventListener("input", applyGalleryFilter);
  }

  document.querySelectorAll('a[href^="#"]').forEach((anchor) => {
    anchor.addEventListener("click", () => {
      const targetId = anchor.getAttribute("href")?.slice(1);
      const target = targetId ? document.getElementById(targetId) : null;
      if (target && target.tagName.toLowerCase() === "details") {
        target.open = true;
      }
    });
  });

  const statusCard = document.querySelector("[data-job-id]");
  if (!statusCard) {
    return;
  }

  const jobId = statusCard.getAttribute("data-job-id");
  const initialStatus = statusCard.getAttribute("data-job-status");
  if (!jobId || !initialStatus || ["completed", "failed"].includes(initialStatus)) {
    return;
  }

  const statusMessage = document.querySelector("#status-message");
  const progressFill = document.querySelector("#progress-fill");
  const progressText = document.querySelector("#status-progress");
  const flowSteps = document.querySelector("#flow-steps");

  const escapeHtml = (value) =>
    String(value || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");

  const renderFlowSteps = (steps) => {
    if (!flowSteps || !Array.isArray(steps)) {
      return;
    }
    flowSteps.innerHTML = steps
      .map((step, index) => {
        const note = step.note ? `<small>${escapeHtml(step.note)}</small>` : "<small></small>";
        const number = String(index + 1).padStart(2, "0");
        return `
          <article class="flow-step flow-${step.status || "pending"}" data-flow-step="${index}">
            <span class="flow-index">${number}</span>
            <div>
              <strong>${escapeHtml(step.label)}</strong>
              <p>${escapeHtml(step.description)}</p>
              ${note}
            </div>
          </article>
        `;
      })
      .join("");
  };

  const sync = async () => {
    const response = await fetch(`/api/jobs/${jobId}`);
    if (!response.ok) {
      return;
    }
    const job = await response.json();
    if (statusMessage) {
      statusMessage.textContent = job.message || "";
    }
    if (progressFill) {
      progressFill.style.width = `${job.progress || 0}%`;
    }
    if (progressText) {
      progressText.textContent = `${job.progress || 0}%`;
    }
    renderFlowSteps(job.flow_steps);
    if (["completed", "failed"].includes(job.status)) {
      window.location.reload();
    }
  };

  window.setInterval(sync, 3000);
});
