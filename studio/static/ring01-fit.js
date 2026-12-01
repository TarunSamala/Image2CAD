import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const canvas = document.querySelector("#ring-fit-canvas");
const status = document.querySelector("#ring-fit-status");
const visibility = document.querySelector("#ring-fit-visibility");
const variantButtons = [...document.querySelectorAll("[data-fit-model]")];
const viewButtons = [...document.querySelectorAll("[data-fit-view]")];
const partControls = [...visibility.querySelectorAll("[data-fit-part]")];

function mount(renderer) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 150);
  camera.up.set(0, 0, 1);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const room = new RoomEnvironment();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(room, 0.04).texture;
  room.dispose();
  pmrem.dispose();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x55545b, 1.2));
  const light = new THREE.DirectionalLight(0xffffff, 2.0);
  light.position.set(-9, -14, 23);
  scene.add(light);

  const controls = new OrbitControls(camera, canvas);
  const loader = new OBJLoader();
  const cache = new Map();
  const metal = new THREE.MeshStandardMaterial({ color: 0xcacfd4, metalness: 0.83, roughness: 0.24 });
  const stone = new THREE.MeshPhysicalMaterial({ color: 0xd6ebfb, roughness: 0.11, clearcoat: 1, ior: 2.42, flatShading: true });
  const directions = { angled: [1.05, -1.65, 1.5], face: [0, -0.001, 1], profile: [0, -1, 0] };
  let active = null;
  let activeButton = null;
  let revision = 0;

  const render = () => renderer.render(scene, camera);
  controls.addEventListener("change", render);

  const resize = () => {
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
    camera.aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
    camera.updateProjectionMatrix();
    render();
  };
  const frame = (view) => {
    if (!active) return;
    const sphere = new THREE.Box3().setFromObject(active).getBoundingSphere(new THREE.Sphere());
    const vertical = THREE.MathUtils.degToRad(camera.fov / 2);
    const limiting = Math.min(vertical, Math.atan(Math.tan(vertical) * camera.aspect));
    const distance = sphere.radius / Math.sin(limiting) * 1.08;
    controls.target.copy(sphere.center);
    controls.minDistance = sphere.radius * 0.7;
    controls.maxDistance = sphere.radius * 10;
    camera.position.copy(sphere.center).addScaledVector(new THREE.Vector3(...directions[view]).normalize(), distance);
    controls.update();
    render();
  };
  const updateVisibility = () => {
    if (!active) return;
    const enabled = new Map(partControls.map(input => [input.dataset.fitPart, input.checked]));
    active.traverse(part => { if (part.isMesh) part.visible = enabled.get(part.userData.group) === true; });
    render();
  };

  function loadModel(url) {
    if (!cache.has(url)) {
      cache.set(url, loader.loadAsync(url).then(model => {
        model.traverse(part => {
          if (!part.isMesh) return;
          const name = part.name.toLowerCase();
          const group = name === "diamond" ? "stone" : name === "band" ? "band" : name.startsWith("prong_") ? "claws" : "setting";
          part.userData.group = group;
          part.material = group === "stone" ? stone : metal;
        });
        return model;
      }).catch(error => {
        cache.delete(url);
        throw error;
      }));
    }
    return cache.get(url);
  }

  async function selectVariant(button) {
    const selectedRevision = ++revision;
    status.hidden = false;
    status.textContent = `Loading ${button.textContent.trim().toLowerCase()}…`;
    try {
      const model = await loadModel(button.dataset.fitModel);
      if (selectedRevision !== revision) return;
      const first = !active;
      if (active) scene.remove(active);
      active = model;
      scene.add(active);
      activeButton = button;
      for (const control of variantButtons) control.setAttribute("aria-pressed", String(control === activeButton));
      visibility.disabled = false;
      for (const control of viewButtons) control.disabled = false;
      updateVisibility();
      if (first) frame("angled");
      status.hidden = true;
    } catch {
      if (selectedRevision === revision) status.textContent = "The assembly preview could not be loaded. The comparisons and STEP downloads are available below.";
    }
  }

  resize();
  new ResizeObserver(resize).observe(canvas);
  for (const button of variantButtons) button.addEventListener("click", () => selectVariant(button));
  for (const button of viewButtons) {
    button.disabled = true;
    button.addEventListener("click", () => frame(button.dataset.fitView));
  }
  for (const input of partControls) input.addEventListener("change", updateVisibility);
  selectVariant(variantButtons[0]);
}

try {
  mount(new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }));
} catch {
  status.textContent = "3D preview is unavailable in this browser. The comparisons and STEP downloads are available below.";
  for (const button of [...variantButtons, ...viewButtons]) button.disabled = true;
}
