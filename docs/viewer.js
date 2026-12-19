// The preview uses independent, full-size GIF frames with a shared palette.
// Extract them as single-image GIFs so browsers can seek without a video codec.
function splitFrames(bytes) {
  const headerEnd = 13 + 3 * (2 << (bytes[10] & 7));
  const header = bytes.subarray(0, headerEnd);
  const frames = [];
  let offset = headerEnd;
  while (offset < bytes.length && bytes[offset] !== 0x3b) {
    const start = offset;
    const block = bytes[offset++];
    if (block === 0x21) {
      offset++; // Extension label
    } else if (block === 0x2c) {
      offset += 8; // Left, top, width and height
      const flags = bytes[offset++];
      if (flags & 0x80) offset += 3 * (2 << (flags & 7));
      offset++; // LZW minimum code size
    } else {
      throw new Error("Invalid GIF block");
    }
    while (bytes[offset]) offset += bytes[offset] + 1;
    if (offset++ >= bytes.length) throw new Error("Truncated GIF");
    if (block === 0x2c) {
      const frame = new Blob([header, bytes.subarray(start, offset), new Uint8Array([0x3b])],
                             {type: "image/gif"});
      frames.push(URL.createObjectURL(frame));
    }
  }
  if (!frames.length) throw new Error("Empty preview");
  return frames;
}

const preview = "kidney.gif?v=hot";
const view = document.querySelector("#view");
const help = document.querySelector("#help");
const slider = document.querySelector("#angle");
const play = document.querySelector("#play");
const reset = document.querySelector("#reset");

async function start() {
  const response = await fetch(preview);
  if (!response.ok) throw new Error("Preview unavailable");
  const frames = splitFrames(new Uint8Array(await response.arrayBuffer()));
  let current = 0;
  let timer;
  let drag;
  function seek(index) {
    current = ((index % frames.length) + frames.length) % frames.length;
    view.src = frames[current];
    slider.value = current;
    slider.setAttribute("aria-valuetext", Math.round(current * 360 / frames.length) + " degrees");
  }
  function pause() {
    clearInterval(timer);
    timer = undefined;
    play.textContent = "Play";
  }
  function rotate() {
    timer = setInterval(() => seek(current + 1), 90);
    play.textContent = "Pause";
  }
  play.onclick = () => timer ? pause() : rotate();
  reset.onclick = () => { pause(); seek(0); };
  slider.max = frames.length - 1;
  slider.oninput = () => { pause(); seek(Number(slider.value)); };
  view.onpointerdown = event => {
    if (!event.isPrimary) return;
    pause();
    view.setPointerCapture(event.pointerId);
    drag = {x: event.clientX, index: current};
  };
  view.onpointermove = event => {
    if (!drag || !event.isPrimary) return;
    const turns = (event.clientX - drag.x) / view.clientWidth;
    seek(drag.index + Math.round(turns * frames.length));
  };
  view.onlostpointercapture = () => { drag = undefined; };
  play.disabled = reset.disabled = slider.disabled = false;
  help.textContent = "Drag horizontally to rotate or use the slider to step through the 360° orbit.";
  seek(0);
  view.hidden = false;
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) rotate();
}

start().catch(() => {
  view.src = preview;
  view.hidden = false;
  help.textContent = "Interactive controls unavailable. Open the GIF for continuous playback.";
  view.onclick = () => location.assign("kidney.gif");
});
