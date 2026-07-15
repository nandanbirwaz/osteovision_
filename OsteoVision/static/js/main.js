// Image preview + loading indicator for the upload form
document.addEventListener("DOMContentLoaded", () => {
  const input = document.getElementById("xray");
  const preview = document.getElementById("preview");
  const fileLabel = document.getElementById("file-label");
  const form = document.getElementById("upload-form");
  const runBtn = document.getElementById("run-btn");
  const loading = document.getElementById("loading");
  const dropzone = document.getElementById("dropzone");

  if (!input) return;

  const showFile = (file) => {
    if (!file) return;
    fileLabel.textContent = file.name;
    const reader = new FileReader();
    reader.onload = (e) => {
      preview.src = e.target.result;
      preview.classList.remove("hidden");
    };
    reader.readAsDataURL(file);
  };

  input.addEventListener("change", () => showFile(input.files[0]));

  if (dropzone) {
    ["dragenter", "dragover"].forEach((ev) =>
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      })
    );
    dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer.files.length) {
        input.files = e.dataTransfer.files;
        showFile(input.files[0]);
      }
    });
  }

  if (form) {
    form.addEventListener("submit", () => {
      if (!input.files.length) return;
      runBtn.disabled = true;
      loading.classList.remove("hidden");
    });
  }
});
