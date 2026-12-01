import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const canvas = document.querySelector("#parametric-canvas");
const diameter = document.querySelector("#parametric-diameter");
const diameterControls = document.querySelector("#parametric-diameter-controls");
const modelSelect = document.querySelector("#parametric-model");
const title = document.querySelector("#parametric-title");
const status = document.querySelector("#parametric-status");
const statusMessage = document.querySelector("#parametric-status-message");
const progressBar = document.querySelector("#parametric-progress-bar");
const download = document.querySelector("#parametric-download");
const exportButton = document.querySelector("#parametric-export");
const exportStatus = document.querySelector("#parametric-export-status");
const edit = document.querySelector("#parametric-edit");
const editActions = document.querySelector("#parametric-edit-actions");
const selection = document.querySelector("#parametric-selection");
const hideSelected = document.querySelector("#parametric-hide");
const reset = document.querySelector("#parametric-reset");
const sizeInputs = [...document.querySelectorAll("[data-part-size]")];
const sidebar = document.querySelector("#parametric-sidebar");
const assemblyControls = document.querySelector("#parametric-controls");
const referenceCard = document.querySelector("#parametric-reference-card");
const referenceInput = document.querySelector("#parametric-reference-upload");
const referenceImage = document.querySelector("#parametric-reference-image");
const referenceName = document.querySelector("#parametric-reference-name");
const referenceStatus = document.querySelector("#parametric-reference-status");
const generate = document.querySelector("#parametric-generate");
const LOAD_WINDOW_MS = 10_000;
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const dragPlane = new THREE.Plane();
const dragPoint = new THREE.Vector3();
let selected = null;
let drag = null;
let loading = false;
let exporting = false;
const models = new Map();
const partOrigins = new WeakMap();
const objLoader = new OBJLoader();
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(39, 1, 0.1, 160);
const meshRoot = new THREE.Group();
scene.add(meshRoot, new THREE.HemisphereLight(0xffffff, 0x777b83, 0.7));
const key = new THREE.DirectionalLight(0xffffff, 2);
key.position.set(-8, -20, 35);
const fill = new THREE.DirectionalLight(0xf2f5ff, 0.75);
fill.position.set(18, 14, 8);
scene.add(key, fill);

const gold = new THREE.MeshStandardMaterial({ color: 0xe0b45b, metalness: 0.48, roughness: 0.29 });
const silver = new THREE.MeshStandardMaterial({ color: 0xdfdfe1, metalness: 0.97, roughness: 0.16 });
const diamond = new THREE.MeshPhysicalMaterial({
  color: 0xf5f6f9, roughness: 0.075, ior: 2.42, clearcoat: 0.75, clearcoatRoughness: 0.08,
});
let renderer;
let controls;

function initializeViewer() {
  if (renderer) return;
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const room = new RoomEnvironment();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(room, 0.04).texture;
  scene.environmentIntensity = 1.15;
  room.dispose();
  pmrem.dispose();
  camera.up.set(0, 0, 1);
  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.minDistance = 5;
  controls.maxDistance = 88;
  resizeViewer();
  renderer.setAnimationLoop(() => {
    if (!drag) controls.update();
    renderer.render(scene, camera);
  });
}

function frameView() {
  const bounds = new THREE.Box3();
  meshRoot.traverse(node => {
    if (node.isMesh && node.visible) bounds.expandByObject(node);
  });
  if (bounds.isEmpty()) return;
  const sphere = bounds.getBoundingSphere(new THREE.Sphere());
  const vertical = THREE.MathUtils.degToRad(camera.fov) / 2;
  const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
  const distance = sphere.radius / Math.sin(Math.min(vertical, horizontal)) * 1.12;
  controls.target.copy(sphere.center);
  const direction = new THREE.Vector3(19, -29, 17).normalize();
  camera.position.copy(sphere.center).addScaledVector(direction, distance);
  controls.update();
}

function selectPart(part) {
  if (selected) selected.material.emissive.setHex(0);
  selected = part;
  if (selected) selected.material.emissive.setHex(0x222838);
  selection.hidden = !selected;
  selection.textContent = selected ? `${selected.name.replaceAll("_", " ")} selected` : "";
  updateControls();
}

function finishDrag() {
  if (!drag) return;
  const id = drag.pointerId;
  drag = null;
  controls.enabled = true;
  canvas.classList.remove("dragging");
  if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
}

function resetAssembly() {
  finishDrag();
  selectPart(null);
  meshRoot.traverse(node => {
    if (!node.isMesh) return;
    node.visible = true;
    node.position.copy(partOrigins.get(node));
    node.scale.setScalar(1);
  });
  for (const input of sizeInputs) {
    input.value = "100";
    input.parentElement.querySelector("output").textContent = "100%";
  }
  updateControls();
  frameView();
}

function setRay(event) {
  const bounds = canvas.getBoundingClientRect();
  pointer.set(
    (event.clientX - bounds.left) / bounds.width * 2 - 1,
    1 - (event.clientY - bounds.top) / bounds.height * 2
  );
  raycaster.setFromCamera(pointer, camera);
}

const modelURL = (size, extension) => new URL(`./parametric/solitaire_${size}.${extension}`, import.meta.url).href;
const currentModel = () => modelSelect?.value === "ring01" ? "ring01" : diameter.value;

function partKind(name) {
  if (name === "Band") return "ring";
  if (name === "Diamond") return "diamond";
  if (name.startsWith("Prong")) return "prongs";
  return null;
}

function prepareParts(model, uploaded) {
  model.traverse(node => {
    if (!node.isMesh) return;
    const kind = partKind(node.name);
    node.material = (kind === "diamond" ? diamond : uploaded ? silver : gold).clone();
    node.geometry.computeBoundingBox();
    const bounds = node.geometry.boundingBox;
    const pivot = bounds.getCenter(new THREE.Vector3());
    if (kind === "ring") pivot.z = bounds.max.z;
    if (kind === "prongs") pivot.z = bounds.min.z;
    node.geometry.translate(-pivot.x, -pivot.y, -pivot.z);
    node.position.add(pivot);
    partOrigins.set(node, node.position.clone());
  });
}

async function loadRing01() {
  const directory = new URL("./parametric/ring01/", import.meta.url);
  const response = await fetch(new URL("parts.json", directory));
  if (!response.ok) throw new Error("Ring01 parts are unavailable.");
  const { parts } = await response.json();
  const loader = new STLLoader();
  const meshes = await Promise.all(parts.map(async part => {
    const geometry = await loader.loadAsync(new URL(part.file, directory).href);
    const mesh = new THREE.Mesh(geometry);
    mesh.name = part.label;
    return mesh;
  }));
  return new THREE.Group().add(...meshes);
}

function updateControls() {
  const hasAssembly = meshRoot.children.length > 0;
  const hasReference = !referenceImage.hidden;
  let hasVisibleParts = false;
  meshRoot.traverse(node => {
    if (node.isMesh && node.visible) hasVisibleParts = true;
  });
  edit.disabled = loading || !hasAssembly;
  reset.disabled = loading || !hasAssembly;
  hideSelected.disabled = loading || !selected;
  exportButton.disabled = loading || exporting || !hasVisibleParts;
  generate.disabled = loading || !hasReference;
  referenceCard.hidden = !hasReference;
  assemblyControls.hidden = !hasAssembly;
  sidebar.hidden = !hasAssembly && !hasReference;
  for (const control of [modelSelect, diameter, referenceInput, ...sizeInputs]) {
    if (control) control.disabled = loading;
  }
}

async function showAssembly() {
  if (generate.disabled) return;
  const key = currentModel();
  const uploaded = key === "ring01";
  finishDrag();
  selectPart(null);
  loading = true;
  statusMessage.textContent = "Loading ring assembly…";
  status.hidden = false;
  progressBar.hidden = false;
  updateControls();
  const start = performance.now();
  const updateProgress = () => {
    const elapsed = Math.min(LOAD_WINDOW_MS, performance.now() - start);
    progressBar.value = elapsed / LOAD_WINDOW_MS * 100;
  };
  updateProgress();
  let timeout;
  const interval = setInterval(updateProgress, 100);
  const loadingWindow = new Promise(resolve => { timeout = setTimeout(resolve, LOAD_WINDOW_MS); });
  try {
    initializeViewer();
    if (!models.has(key)) {
      const model = uploaded ? await loadRing01() : await objLoader.loadAsync(modelURL(key, "obj"));
      prepareParts(model, uploaded);
      models.set(key, model);
    }
    await loadingWindow;
    meshRoot.clear();
    meshRoot.add(models.get(key));
    diameterControls.hidden = uploaded;
    title.textContent = uploaded ? "Ring01" : "Solitaire ring";
    download.href = uploaded ? modelSelect.dataset.originalUrl : modelURL(key, "step");
    download.textContent = uploaded ? "Download original STL" : "Download original STEP";
    resetAssembly();
    status.hidden = true;
  } catch {
    statusMessage.textContent = "The ring assembly could not be loaded.";
    progressBar.hidden = true;
  } finally {
    clearTimeout(timeout);
    clearInterval(interval);
    loading = false;
    updateControls();
  }
}

generate.addEventListener("click", showAssembly);
modelSelect?.addEventListener("change", () => { diameterControls.hidden = currentModel() === "ring01"; });
sizeInputs.forEach(input => input.addEventListener("input", () => {
  const size = Number(input.value) / 100;
  input.parentElement.querySelector("output").textContent = `${input.value}%`;
  meshRoot.traverse(node => {
    if (!node.isMesh || partKind(node.name) !== input.dataset.partSize) return;
    if (input.dataset.partSize === "ring") node.scale.set(size, 1, size);
    else node.scale.setScalar(size);
  });
}));
referenceInput.addEventListener("change", async () => {
  const previous = referenceImage.getAttribute("src");
  if (previous) URL.revokeObjectURL(previous);
  referenceImage.removeAttribute("src");
  referenceImage.hidden = true;
  referenceName.textContent = "PNG, JPG or WebP";
  referenceStatus.hidden = true;
  updateControls();
  const file = referenceInput.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  referenceImage.src = url;
  try {
    await referenceImage.decode();
    if (referenceImage.getAttribute("src") === url) {
      referenceImage.hidden = false;
      referenceName.textContent = file.name;
    }
  } catch {
    if (referenceImage.getAttribute("src") === url) {
      URL.revokeObjectURL(url);
      referenceImage.removeAttribute("src");
      referenceInput.value = "";
      referenceStatus.textContent = "This image could not be opened.";
      referenceStatus.hidden = false;
    }
  }
  updateControls();
});
exportButton.addEventListener("click", async () => {
  exporting = true;
  exportStatus.hidden = false;
  exportStatus.textContent = "Preparing GLB…";
  updateControls();
  try {
    const filename = meshRoot.children[0] === models.get("ring01") ? "ring01-assembly.glb" : "solitaire-assembly.glb";
    const savedAssembly = new THREE.Group();
    savedAssembly.name = title.textContent;
    savedAssembly.rotation.x = -Math.PI / 2;
    // The Studio coordinates use a millimetre-sized display frame. GLB uses metres.
    savedAssembly.scale.setScalar(0.001);
    const model = meshRoot.clone(true);
    model.traverse(node => {
      if (node.isMesh && node.visible) {
        node.material = node.material.clone();
        node.material.emissive.setHex(0);
      }
    });
    savedAssembly.add(model);
    const { GLTFExporter } = await import("three/addons/exporters/GLTFExporter.js");
    const buffer = await new GLTFExporter().parseAsync(savedAssembly, { binary: true, onlyVisible: true });
    const href = URL.createObjectURL(new Blob([buffer], { type: "model/gltf-binary" }));
    const link = document.createElement("a");
    link.href = href;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(href), 20_000);
    exportStatus.hidden = true;
  } catch {
    exportStatus.textContent = "The GLB could not be prepared.";
  } finally {
    exporting = false;
    updateControls();
  }
});
edit.addEventListener("click", () => {
  const enabled = edit.getAttribute("aria-pressed") === "false";
  finishDrag();
  selectPart(null);
  edit.setAttribute("aria-pressed", String(enabled));
  edit.textContent = enabled ? "Done" : "Edit";
  canvas.classList.toggle("editing", enabled);
  editActions.hidden = !enabled;
});
hideSelected.addEventListener("click", () => {
  if (!selected) return;
  selected.visible = false;
  selectPart(null);
});
canvas.addEventListener("pointerdown", event => {
  if (edit.disabled || edit.getAttribute("aria-pressed") !== "true" || event.button !== 0 || !event.isPrimary) return;
  setRay(event);
  const parts = [];
  meshRoot.traverse(node => {
    if (node.isMesh && node.visible) parts.push(node);
  });
  const hit = raycaster.intersectObjects(parts, false)[0];
  selectPart(hit?.object ?? null);
  if (!hit) return;
  event.stopImmediatePropagation();
  controls.enabled = false;
  dragPlane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(dragPoint), hit.point);
  const anchor = selected.parent.worldToLocal(hit.point);
  drag = { pointerId: event.pointerId, offset: selected.position.clone().sub(anchor) };
  canvas.setPointerCapture(event.pointerId);
  canvas.classList.add("dragging");
}, true);
canvas.addEventListener("pointermove", event => {
  if (event.pointerId !== drag?.pointerId) return;
  setRay(event);
  if (raycaster.ray.intersectPlane(dragPlane, dragPoint)) {
    selected.position.copy(selected.parent.worldToLocal(dragPoint).add(drag.offset));
  }
});
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
  canvas.addEventListener(type, event => {
    if (event.pointerId === drag?.pointerId) finishDrag();
  });
}
reset.addEventListener("click", resetAssembly);
function resizeViewer() {
  if (!renderer) return;
  const { clientWidth: width, clientHeight: height } = canvas;
  if (width === 0 || height === 0) return;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
}

new ResizeObserver(resizeViewer).observe(canvas);
updateControls();
