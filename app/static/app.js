const $ = (selector) => document.querySelector(selector);
let selectedFile = null;
let result = null;
let imageUrl = null;

async function checkHealth() {
  try {
    const response = await fetch("/health");
    const data = await response.json();
    $("#status").textContent = data.ready ? "OCR engine ready" : "OCR engine unavailable. Install Tesseract and restart the server.";
    $("#extract").disabled = !data.ready || !selectedFile;
  } catch {
    $("#status").textContent = "Server unavailable.";
  }
}

function chooseFile(file) {
  if (!file) return;
  if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
    $("#error").textContent = "Choose a JPEG, PNG or WebP image.";
    return;
  }
  selectedFile = file;
  $("#error").textContent = "";
  $("#drop").textContent = file.name;
  $("#output").hidden = true;
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = URL.createObjectURL(file);
  $("#preview").src = imageUrl;
  checkHealth();
}

$("#image").addEventListener("change", (event) => chooseFile(event.target.files[0]));
$("#drop").addEventListener("dragover", (event) => { event.preventDefault(); $("#drop").classList.add("over"); });
$("#drop").addEventListener("dragleave", () => $("#drop").classList.remove("over"));
$("#drop").addEventListener("drop", (event) => {
  event.preventDefault();
  $("#drop").classList.remove("over");
  chooseFile(event.dataTransfer.files[0]);
});

function drawBoxes() {
  const image = $("#preview");
  const layer = $("#boxes");
  layer.replaceChildren();
  if (!result || !image.clientWidth) return;
  const sx = image.clientWidth / result.width;
  const sy = image.clientHeight / result.height;
  for (const line of result.lines) {
    const [x1, y1, x2, y2] = line.bbox;
    const box = document.createElement("div");
    box.className = "box";
    box.title = `${line.text} (${Math.round(line.confidence * 100)}%)`;
    Object.assign(box.style, {
      left: `${x1 * sx}px`, top: `${y1 * sy}px`,
      width: `${(x2 - x1) * sx}px`, height: `${(y2 - y1) * sy}px`,
    });
    layer.appendChild(box);
  }
}

window.addEventListener("resize", drawBoxes);
$("#preview").addEventListener("load", drawBoxes);

$("#extract").addEventListener("click", async () => {
  $("#error").textContent = "";
  $("#extract").disabled = true;
  $("#extract").textContent = "Reading…";
  const body = new FormData();
  body.append("image", selectedFile);
  body.append("document_type", $("#kind").value);
  try {
    const response = await fetch("/api/extract", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Extraction failed.");
    result = data;
    $("#type").textContent = `Document type: ${data.document_type}`;
    $("#text").textContent = data.text || "No text detected.";
    $("#warnings").replaceChildren();
    for (const warning of data.warnings) {
      const li = document.createElement("li");
      li.textContent = warning;
      $("#warnings").appendChild(li);
    }
    $("#fields").replaceChildren();
    for (const [key, field] of Object.entries(data.fields)) {
      const name = document.createElement("dt");
      name.textContent = key.replaceAll("_", " ");
      const value = document.createElement("dd");
      value.textContent = `${field.value} · ${Math.round(field.confidence * 100)}% OCR confidence`;
      $("#fields").append(name, value);
    }
    $("#output").hidden = false;
    drawBoxes();
  } catch (error) {
    $("#error").textContent = error.message;
  } finally {
    $("#extract").textContent = "Extract data";
    $("#extract").disabled = false;
  }
});

$("#download").addEventListener("click", () => {
  if (!result) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "document-extraction.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

checkHealth();
