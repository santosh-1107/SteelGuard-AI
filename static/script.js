/* SteelGuard AI dashboard: upload, preview, analyze, render results. */

const MAX_FILE_SIZE = 12 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/jpg", "image/png"];
const ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"];

const dropzone = document.getElementById("dropzone");
const imageInput = document.getElementById("imageInput");
const dropzoneEmpty = document.getElementById("dropzoneEmpty");
const previewImage = document.getElementById("previewImage");
const fileRow = document.getElementById("fileRow");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");
const removeImageButton = document.getElementById("removeImage");
const analyzeButton = document.getElementById("analyzeButton");
const analyzeLabel = analyzeButton.querySelector(".btn-label");
const uploadError = document.getElementById("uploadError");
const resultEmpty = document.getElementById("resultEmpty");
const resultContent = document.getElementById("resultContent");
const verdictCard = document.getElementById("verdictCard");
const verdictTitle = document.getElementById("verdictTitle");
const verdictNote = document.getElementById("verdictNote");
const classList = document.getElementById("classList");
const inferenceTime = document.getElementById("inferenceTime");
const thresholdNote = document.getElementById("thresholdNote");
const camPanel = document.getElementById("camPanel");
const camCaption = document.getElementById("camCaption");
const camTabs = document.getElementById("camTabs");
const camOriginal = document.getElementById("camOriginal");
const camOverlay = document.getElementById("camOverlay");
const camNote = document.getElementById("camNote");
const analyzedFile = document.getElementById("analyzedFile");
const modelReady = document.getElementById("statusChip").classList.contains("is-ready");

let selectedFile = null;
let isBusy = false;
let lastUploadedFile = null;  // last image sent to the server
let explainedClass = null;    // class shown in the Grad-CAM panel

function showError(message) {
  uploadError.textContent = message;
  uploadError.hidden = false;
}

function clearError() {
  uploadError.hidden = true;
  uploadError.textContent = "";
}

function formatSize(bytes) {
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(2)} MB`
    : `${(bytes / 1024).toFixed(1)} KB`;
}

function hasAllowedExtension(name) {
  const parts = name.toLowerCase().split(".");
  return parts.length > 1 && ALLOWED_EXTENSIONS.includes(parts.pop());
}

function selectFile(file) {
  clearError();
  if (!file) return;

  if (!ALLOWED_TYPES.includes(file.type) && !hasAllowedExtension(file.name)) {
    showError("Please choose a JPG, JPEG, or PNG image.");
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    showError("That image is larger than 12 MB. Choose a smaller file.");
    return;
  }

  if (previewImage.src) URL.revokeObjectURL(previewImage.src);
  selectedFile = file;
  previewImage.src = URL.createObjectURL(file);
  previewImage.hidden = false;
  dropzoneEmpty.hidden = true;
  fileRow.hidden = false;
  fileName.textContent = file.name;
  fileSize.textContent = formatSize(file.size);
  analyzeButton.disabled = isBusy || !modelReady;

  if (!modelReady) {
    showError("The CNN is not trained yet. Run python train.py, then reload the page.");
  }
}

function clearFile() {
  if (previewImage.src) URL.revokeObjectURL(previewImage.src);
  selectedFile = null;
  imageInput.value = "";
  previewImage.hidden = true;
  previewImage.removeAttribute("src");
  dropzoneEmpty.hidden = false;
  fileRow.hidden = true;
  analyzeButton.disabled = true;
  clearError();
  lastUploadedFile = null;
  hideGradcam();
}

function renderResult(data) {
  const overall = data.overall;
  const hasDefect = overall.defect_detected;

  verdictCard.className = `verdict ${hasDefect ? "is-defect" : "is-clean"}`;
  verdictTitle.textContent = hasDefect ? "Defect Detected" : "No Defect";
  const tuned = data.threshold_source === "tuned on validation set";
  verdictNote.textContent = hasDefect
    ? `${overall.detected_count} of 4 classes are at or above their ${tuned ? "tuned" : "0.5"} threshold.`
    : `All four class scores are below their ${tuned ? "tuned" : "0.5"} threshold.`;

  classList.innerHTML = "";
  data.predictions.forEach((prediction) => {
    const row = document.createElement("li");
    row.className = `class-row ${prediction.detected ? "is-detected" : ""}`;

    const top = document.createElement("div");
    top.className = "class-top";

    const name = document.createElement("span");
    name.className = "class-name";
    const pip = document.createElement("span");
    pip.className = "class-pip";
    name.append(pip, `${prediction.name} — ${prediction.detected ? "Defect detected" : "No defect"}`);

    const status = document.createElement("span");
    status.className = "class-status";
    status.textContent = prediction.detected ? "FLAGGED" : "CLEAR";

    const score = document.createElement("span");
    score.className = "class-score";
    score.textContent = `${prediction.percentage.toFixed(1)}%`;
    score.title = `Decision threshold ${prediction.threshold.toFixed(2)}`;

    top.append(name, status, score);

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${Math.min(prediction.percentage, 100)}%`;
    track.append(fill);

    row.append(top, track);
    classList.append(row);
  });

  inferenceTime.textContent = `${data.inference_ms.toFixed(1)} ms inference`;

  if (data.gradcam && !data.gradcam.error) {
    showGradcam(data.gradcam);
  } else {
    hideGradcam(data.gradcam && data.gradcam.error ? data.gradcam.error : "");
  }
  if (thresholdNote) {
    const values = data.predictions.map((item) => item.threshold.toFixed(2)).join(" / ");
    thresholdNote.textContent = tuned
      ? `Tuned thresholds ${values}`
      : "Threshold 0.50";
  }
  analyzedFile.textContent = data.filename || "";
  resultEmpty.hidden = true;
  resultContent.hidden = false;
}

function buildCamTabs() {
  camTabs.innerHTML = "";
  for (let classId = 1; classId <= 4; classId += 1) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "cam-tab";
    button.dataset.classId = String(classId);
    button.textContent = `Class ${classId}`;
    button.addEventListener("click", () => requestGradcam(classId));
    camTabs.append(button);
  }
}

function markActiveTab(classId) {
  camTabs.querySelectorAll(".cam-tab").forEach((button) => {
    button.classList.toggle("is-active", Number(button.dataset.classId) === classId);
  });
}

function showGradcam(explanation) {
  clearError();
  explainedClass = explanation.class_id;
  camOriginal.src = `data:image/png;base64,${explanation.original_image}`;
  camOverlay.src = `data:image/png;base64,${explanation.overlay_image}`;
  camCaption.textContent = `Selected: ${explanation.class_name}`;
  camNote.textContent =
    "Warmer areas contributed more to this class score. This is an attention map, not a defect segmentation mask.";
  camPanel.hidden = false;
  camPanel.classList.remove("is-loading");
  if (!camTabs.children.length) buildCamTabs();
  markActiveTab(explainedClass);
}

function hideGradcam(reason) {
  camPanel.hidden = true;
  camOriginal.removeAttribute("src");
  camOverlay.removeAttribute("src");
  if (reason) showError(reason);
}

async function requestGradcam(classId) {
  if (!lastUploadedFile || isBusy) return;

  camPanel.classList.add("is-loading");
  const body = new FormData();
  body.append("image", lastUploadedFile);
  body.append("class_id", String(classId));

  try {
    const response = await fetch("/api/gradcam", { method: "POST", body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "Could not build the Grad-CAM overlay.");
    showGradcam(data);
  } catch (error) {
    showError(error.message);
    markActiveTab(explainedClass);
  } finally {
    camPanel.classList.remove("is-loading");
  }
}

async function analyzeImage() {
  if (!selectedFile || isBusy) return;

  isBusy = true;
  analyzeButton.disabled = true;
  analyzeButton.classList.add("is-busy");
  analyzeLabel.textContent = "Analyzing surface...";
  clearError();

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/api/analyze", { method: "POST", body: formData });
    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      throw new Error(data.error || "The analysis failed. Please try again.");
    }
    lastUploadedFile = selectedFile;
    renderResult(data);
  } catch (error) {
    showError(error.message);
  } finally {
    isBusy = false;
    analyzeButton.classList.remove("is-busy");
    analyzeLabel.textContent = "Analyze image";
    analyzeButton.disabled = !selectedFile || !modelReady;
  }
}

imageInput.addEventListener("change", (event) => selectFile(event.target.files[0]));
removeImageButton.addEventListener("click", (event) => {
  event.preventDefault();
  event.stopPropagation();
  clearFile();
});

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("is-dragging");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragging"));

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("is-dragging");
  selectFile(event.dataTransfer.files[0]);
});

// Prevent the browser from opening a dropped file outside the dropzone.
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());

analyzeButton.addEventListener("click", analyzeImage);
