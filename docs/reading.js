/**
 * The eight X-rays from 03-pneumonia-xray that the model got most wrong, in the
 * order of wrong_xrays.png, with what they really show and how sure the model
 * was that it saw pneumonia.
 */
const FILMS = [
  { truth: "pneumonia", sure: 0.48 },
  { truth: "pneumonia", sure: 0.36 },
  { truth: "healthy", sure: 1.0 },
  { truth: "healthy", sure: 1.0 },
  { truth: "healthy", sure: 1.0 },
  { truth: "healthy", sure: 1.0 },
  { truth: "healthy", sure: 0.99 },
  { truth: "healthy", sure: 0.99 },
];
const ORDER = [1, 7, 5, 0, 3, 6, 4, 2];
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id);

let at = 0;
let right = 0;
let read = 0;

function circle(button) {
  // A loop drawn by hand, a little different each time.
  const w = button.offsetWidth + 20;
  const h = button.offsetHeight + 12;
  const j = () => (Math.random() - 0.5) * 10;
  const d = `M${w * 0.62 + j()} ${2 + j() / 3} C${w * 0.1} ${-4 + j()} ${-8 + j() / 2} ${h * 0.36} ${6 + j() / 2} ${h * 0.64} S${w * 0.62} ${h + 8 + j() / 2} ${w * 0.92} ${h * 0.68} S${w * 0.8 + j()} ${-3} ${w * 0.4 + j()} ${4}`;
  button.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true"><path pathLength="1" d="${d}"/></svg>`);
}

$("calls").addEventListener("click", (e) => {
  const button = e.target.closest("button");
  if (!button || button.disabled) return;
  const { truth, sure } = FILMS[ORDER[at]];
  const call = button.dataset.call;
  read++;
  if (call === truth) right++;
  circle(button);
  for (const b of $("calls").children) {
    b.disabled = true;
    b.classList.toggle("struck", b !== button);
  }
  const model = truth === "healthy" ? `was ${Math.round(sure * 100)}% sure it was pneumonia` : `said healthy, and was only ${Math.round((1 - sure) * 100)}% sure`;
  $("told").innerHTML = `<b>${call === truth ? "You got it." : "It fooled you too."}</b> This child ${truth === "healthy" ? "was healthy" : "had pneumonia"}. My model ${model}.`;
  $("next").hidden = false;
  $("next").textContent = at === FILMS.length - 1 ? "start again" : "next X-ray";
  $("tally").textContent = `you ${right}, model 0`;
});
$("next").addEventListener("click", () => {
  at = (at + 1) % FILMS.length;
  if (!at) right = read = 0;
  for (const b of $("calls").children) {
    b.disabled = false;
    b.classList.remove("struck");
    b.querySelector("svg")?.remove();
  }
  $("told").textContent = "";
  $("next").hidden = true;
  show(ORDER[at]);
});

/* The film. Bright parts of an X-ray are bone, so here brightness is also height. */

const GRID = 200;
const VERTEX = `#version 300 es
in vec2 a_pos;
uniform mat4 u_camera;
uniform sampler2D u_films;
uniform vec2 u_from, u_to;
uniform float u_scan;
out vec2 v_uv;
out float v_high;
float high(vec2 film, vec2 uv) { return textureLod(u_films, (film + clamp(uv, .004, .996)) * .25 + vec2(0., .5), 0.).r; }
void main() {
  v_uv = a_pos * .5 + .5;
  float side = smoothstep(1., .72, abs(a_pos.x)) * smoothstep(1., .8, abs(a_pos.y));
  float past = u_scan - v_uv.y;
  float h = mix(high(u_from, v_uv), high(u_to, v_uv), step(0., past)) * smoothstep(0., .09, abs(past));
  v_high = h;
  gl_Position = u_camera * vec4(a_pos.x, (h * .2 + (1. - a_pos.x * a_pos.x * .9) * .16) * side, a_pos.y, 1.);
}`;
const FRAGMENT = `#version 300 es
precision highp float;
in vec2 v_uv;
in float v_high;
uniform sampler2D u_films;
uniform vec2 u_from, u_to;
uniform float u_scan;
out vec4 colour;
float film(vec2 cell, vec2 uv) {
  vec2 at = (cell + clamp(uv, .004, .996)) * .25;
  float tone = texture(u_films, at).r;
  return tone * mix(1., smoothstep(.12, .72, texture(u_films, at + vec2(0., .5)).r), .8);
}
void main() {
  float past = u_scan - v_uv.y;
  float tone = mix(film(u_from, v_uv), film(u_to, v_uv), step(0., past));
  float at = v_uv.y * 118.;
  float wide = fwidth(at);
  float thick = mix(.03, .47, pow(tone, .85));
  float line = 1. - smoothstep(thick - wide * .75, thick + wide * .75, abs(fract(at) - .5));
  line = mix(line, thick * 2., smoothstep(.42, .9, wide));
  vec3 bone = mix(vec3(.34, .41, .5), vec3(.97, .99, 1.), smoothstep(.15, .95, tone)) * (.55 + .75 * v_high);
  vec3 c = mix(vec3(.04, .04, .05), bone, line * (.25 + .75 * tone));
  float on = step(.0005, u_scan) * step(u_scan, 1.12);
  c += vec3(.75, .88, 1.) * (exp(-abs(past) * 40.) * line * .7 + exp(-abs(past) * 220.)) * on;
  vec2 e = smoothstep(vec2(0.), vec2(.09, .07), v_uv) * smoothstep(vec2(0.), vec2(.09, .07), 1. - v_uv);
  colour = vec4(c * e.x * e.y, e.x * e.y);
}`;

const canvas = $("film");
const gl = canvas.getContext("webgl2", { alpha: true, antialias: true, premultipliedAlpha: true });
let film = [ORDER[0], ORDER[0]];
let scan = calm ? 2 : 0;
let clock = 0;
const look = { x: 0, y: 0, wantX: 0, wantY: 0 };
let paint = () => {};
function show(next) {
  film = [film[1], next];
  scan = calm ? 2 : 0;
  if (calm) paint(0);
}
addEventListener("pointermove", (e) => {
  look.wantX = (e.clientX / innerWidth) * 2 - 1;
  look.wantY = (e.clientY / innerHeight) * 2 - 1;
});

const picture = new Image();
picture.src = "xrays.webp";
await picture.decode();

function shader() {
  if (!gl) return null;
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  return gl.getProgramParameter(p, gl.LINK_STATUS) ? p : null;
}
const program = shader();

if (program) {
  const n = GRID + 1;
  const points = new Float32Array(n * n * 2);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) points.set([(i / GRID) * 2 - 1, (j / GRID) * 2 - 1], (j * n + i) * 2);
  const faces = new Uint16Array(GRID * GRID * 6);
  for (let j = 0, k = 0; j < GRID; j++)
    for (let i = 0; i < GRID; i++, k += 6) {
      const a = j * n + i;
      faces.set([a, a + n, a + 1, a + 1, a + n, a + n + 1], k);
    }
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, points, gl.STATIC_DRAW);
  const place = gl.getAttribLocation(program, "a_pos");
  gl.enableVertexAttribArray(place);
  gl.vertexAttribPointer(place, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, picture);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const u = Object.fromEntries(["camera", "from", "to", "scan"].map((k) => [k, gl.getUniformLocation(program, `u_${k}`)]));

  /** A camera on a circle round the film, as one column-major matrix. */
  const orbit = (yaw, pitch, far, aspect, up) => {
    const f = 1 / Math.tan((34 * Math.PI) / 360);
    const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
    const [r, t, b] = [[cy, 0, -sy], [-sy * sp, cp, -cy * sp], [sy * cp, sp, cy * cp]];
    const m = new Float32Array(16);
    const [zz, zw] = [-20.1 / 19.9, -4 / 19.9];
    for (let i = 0; i < 3; i++) m.set([(f / aspect) * r[i], f * t[i] - up * b[i], zz * b[i], -b[i]], i * 4);
    m.set([0, up * far, -zz * far + zw, far], 12);
    return m;
  };
  const cell = (i) => [i % 4, Math.floor(i / 4)];
  paint = (dt) => {
    clock += dt;
    if (scan < 1.2) scan += dt / 1.9;
    const follow = 1 - Math.exp(-dt * 5);
    look.x += (look.wantX - look.x) * follow;
    look.y += (look.wantY - look.y) * follow;
    const aspect = canvas.width / canvas.height;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const far = aspect < 1 ? 3.3 / aspect + 0.5 : 4.3;
    gl.uniformMatrix4fv(u.camera, false, orbit(Math.sin(clock * 0.4) * 0.24 + look.x * 0.4, 1.12 + look.y * 0.14, far, aspect, aspect < 1 ? 0.16 : 0.2));
    gl.uniform2f(u.from, ...cell(film[0]));
    gl.uniform2f(u.to, ...cell(film[1]));
    gl.uniform1f(u.scan, Math.min(scan, 1.2));
    gl.drawElements(gl.TRIANGLES, faces.length, gl.UNSIGNED_SHORT, 0);
  };
} else {
  // No WebGL here, so show the film the ordinary way.
  const flat = document.createElement("canvas");
  flat.id = "film";
  flat.setAttribute("aria-label", canvas.getAttribute("aria-label"));
  canvas.replaceWith(flat);
  const pen = flat.getContext("2d");
  paint = () => {
    [flat.width, flat.height] = [innerWidth, innerHeight];
    const side = Math.min(innerWidth, innerHeight * 0.78);
    pen.drawImage(picture, (film[1] % 4) * 256, Math.floor(film[1] / 4) * 256, 256, 256, (innerWidth - side) / 2, innerHeight * 0.06, side, side);
  };
}

function size() {
  const ratio = Math.min(devicePixelRatio, 2);
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  paint(0);
}
addEventListener("resize", size);
size();
let before = performance.now();
let seen = true;
new IntersectionObserver(([e]) => (seen = e.isIntersecting)).observe($("room"));
if (!calm)
  requestAnimationFrame(function loop(time) {
    if (seen) paint(Math.min(0.05, Math.max(0, (time - before) / 1000)));
    before = time;
    requestAnimationFrame(loop);
  });

/* Every test patient, as a dot. */

const fields = await (await fetch("patients.json")).json();
for (const { title, what, rows } of fields) {
  const box = document.createElement("div");
  box.innerHTML = `<h2>${title}</h2><p>${what}</p>`;
  for (const { name, right, wrong } of rows) {
    const all = right + wrong;
    const dots = document.createElement("canvas");
    const line = document.createElement("p");
    line.innerHTML = `${all.toLocaleString("en-US")} ${name}, <b>${wrong ? `${wrong.toLocaleString("en-US")} wrong` : "none wrong"}</b>`;
    box.append(line, dots);
    const lay = () => {
      const pitch = innerWidth < 720 ? 9 : 11;
      const across = Math.max(1, Math.floor(Math.min(innerWidth - 40, 1100) / pitch));
      const down = Math.ceil(all / across);
      const ratio = Math.min(devicePixelRatio, 2);
      const w = Math.min(all, across) * pitch;
      Object.assign(dots, { width: w * ratio, height: down * pitch * ratio });
      Object.assign(dots.style, { width: `${w}px`, height: `${down * pitch}px` });
      const pen = dots.getContext("2d");
      pen.scale(ratio, ratio);
      for (let i = 0; i < all; i++) {
        pen.fillStyle = i < right ? "#cfd6da" : "#ff5b3a";
        pen.beginPath();
        pen.arc(((i % across) + 0.5) * pitch, (Math.floor(i / across) + 0.5) * pitch, pitch * 0.34, 0, 7);
        pen.fill();
      }
    };
    lay();
    addEventListener("resize", lay);
  }
  $("fields").append(box);
}
