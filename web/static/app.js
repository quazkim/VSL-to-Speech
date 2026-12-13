"use strict";

const $ = (id) => document.getElementById(id);
const FRAME_INTERVAL_MS = 66;   // khoảng 15 khung/giây
const MAX_RECORD_MS = 8000;
const COUNTDOWN_SECONDS = 2;    // để kịp đưa tay về tư thế chuẩn bị

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function setStatus(id, message, isError = false) {
  $(id).textContent = message;
  $(id).classList.toggle("error", isError);
}

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Không kết nối được máy chủ. Kiểm tra lại cửa sổ chạy web/server.py.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Máy chủ gặp lỗi. Thử lại nhé.");
  }
  return response;
}

/* ---------- Tab ---------- */
const tabs = [$("tab-sign"), $("tab-text")];

function showTab(tab) {
  for (const t of tabs) {
    const active = t === tab;
    t.setAttribute("aria-selected", String(active));
    t.tabIndex = active ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !active;
  }
  if (tab.id !== "tab-sign") stopCamera();
}
for (const tab of tabs) {
  tab.addEventListener("click", () => showTab(tab));
  tab.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const other = tabs.find((t) => t !== tab);
    showTab(other);
    other.focus();
  });
}

/* ---------- Ký -> Nói ---------- */
const camera = $("camera");
const canvas = document.createElement("canvas");
let stream = null;
let state = "idle";          // idle | countdown | recording | sending
let frames = [];
let captureTimer = null;
let countdownTimer = null;
let startedAt = 0;
const sentence = [];

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch {
    setStatus("sign-status", "Không mở được camera. Hãy cho phép trình duyệt dùng camera rồi thử lại.", true);
    return;
  }
  camera.srcObject = stream;
  $("camera-empty").hidden = true;
  $("camera-button").textContent = "Tắt camera";
  $("record-button").disabled = false;
  setStatus("sign-status", "Sẵn sàng. Nhấn “Bắt đầu ký”.");
}

function stopCamera() {
  if (!stream) return;
  clearInterval(captureTimer);
  clearInterval(countdownTimer);
  stream.getTracks().forEach((track) => track.stop());
  stream = null;
  camera.srcObject = null;
  state = "idle";
  $("camera-empty").hidden = false;
  $("countdown").hidden = true;
  $("rec-badge").hidden = true;
  $("camera-button").textContent = "Bật camera";
  $("record-button").textContent = "Bắt đầu ký";
  $("record-button").disabled = true;
  setStatus("sign-status", "Bật camera rồi ký một từ.");
}

function toggleRecording() {
  if (!stream || state === "sending") return;
  if (state === "idle") startCountdown();
  else if (state === "countdown") cancelCountdown();
  else stopRecording();
}

function startCountdown() {
  state = "countdown";
  let left = COUNTDOWN_SECONDS;
  $("candidates").replaceChildren();
  $("countdown").textContent = left;
  $("countdown").hidden = false;
  $("record-button").textContent = "Huỷ";
  setStatus("sign-status", "Chuẩn bị…");
  countdownTimer = setInterval(() => {
    left -= 1;
    if (left > 0) { $("countdown").textContent = left; return; }
    clearInterval(countdownTimer);
    startRecording();
  }, 1000);
}

function cancelCountdown() {
  clearInterval(countdownTimer);
  state = "idle";
  $("countdown").hidden = true;
  $("record-button").textContent = "Bắt đầu ký";
  setStatus("sign-status", "Đã huỷ.");
}

function startRecording() {
  state = "recording";
  frames = [];
  startedAt = performance.now();
  $("countdown").hidden = true;
  $("rec-badge").hidden = false;
  $("record-button").textContent = "Dừng";
  setStatus("sign-status", "Ký đi, xong thì nhấn “Dừng”.");
  captureFrame();
  captureTimer = setInterval(captureFrame, FRAME_INTERVAL_MS);
}

function captureFrame() {
  const time = Math.round(performance.now() - startedAt);
  if (time > MAX_RECORD_MS) { stopRecording(); return; }
  if (!camera.videoWidth) return;
  // ảnh gửi đi không lật gương, giống video dùng để train
  canvas.width = 640;
  canvas.height = Math.round(640 * camera.videoHeight / camera.videoWidth);
  canvas.getContext("2d").drawImage(camera, 0, 0, canvas.width, canvas.height);
  const blob = new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
  frames.push({ time, blob });
}

async function stopRecording() {
  if (state !== "recording") return;
  state = "sending";
  clearInterval(captureTimer);
  $("rec-badge").hidden = true;
  $("record-button").disabled = true;
  $("record-button").textContent = "Đang nhận diện…";
  setStatus("sign-status", "Đang nhận diện…");
  try {
    if (frames.length < 5) throw new Error("Đoạn quay quá ngắn. Ký chậm lại một chút.");
    const form = new FormData();
    for (const frame of frames) form.append("frames", await frame.blob, "frame.jpg");
    form.append("timestamps", JSON.stringify(frames.map((f) => f.time)));
    const result = await (await request("/api/recognize", { method: "POST", body: form })).json();
    showResult(result);
  } catch (error) {
    setStatus("sign-status", error.message, true);
  }
  state = "idle";
  $("record-button").disabled = !stream;
  $("record-button").textContent = "Bắt đầu ký";
}

function showResult(result) {
  if (result.status === "no_person") return setStatus("sign-status", "Không thấy đủ hai vai. Lùi ra xa camera hơn.", true);
  if (result.status === "no_hands") return setStatus("sign-status", "Không thấy bàn tay. Đưa tay vào trong khung hình.", true);
  const [best] = result.candidates;
  const percent = (value) => `${Math.round(value * 100)}%`;
  if (result.status === "ok") {
    setStatus("sign-status", `Nhận được: ${best.word} (${percent(best.prob)})`);
    addWord(best.word);
    return;
  }
  setStatus("sign-status", "Chưa chắc. Chọn từ đúng, hoặc ký lại.");
  $("candidates").replaceChildren(...result.candidates.map((candidate) => {
    const button = element("button", "chip-button", `${candidate.word} (${percent(candidate.prob)})`);
    button.type = "button";
    button.addEventListener("click", () => {
      addWord(candidate.word);
      $("candidates").replaceChildren();
    });
    return button;
  }));
}

function renderSentence() {
  $("sentence").replaceChildren(...sentence.map((word) => element("li", "chip", word)));
  $("sentence-empty").hidden = sentence.length > 0;
  for (const id of ["speak-sentence", "undo-word", "clear-sentence"]) $(id).disabled = sentence.length === 0;
}

function addWord(word) {
  sentence.push(word);
  renderSentence();
  if ($("auto-speak").checked) speak(word);
}

async function speak(text) {
  try {
    const form = new FormData();
    form.append("text", text);
    const audio = await (await request("/api/speak", { method: "POST", body: form })).blob();
    const url = URL.createObjectURL(audio);
    const sound = new Audio(url);
    sound.addEventListener("ended", () => URL.revokeObjectURL(url));
    await sound.play();
  } catch (error) {
    setStatus("sign-status", `Không phát được giọng nói. ${error.message}`, true);
  }
}

$("camera-button").addEventListener("click", () => (stream ? stopCamera() : startCamera()));
$("record-button").addEventListener("click", toggleRecording);
$("speak-sentence").addEventListener("click", () => speak(sentence.join(" ")));
$("undo-word").addEventListener("click", () => { sentence.pop(); renderSentence(); });
$("clear-sentence").addEventListener("click", () => { sentence.length = 0; renderSentence(); });
document.addEventListener("keydown", (event) => {
  if (event.code !== "Space" || event.repeat || $("panel-sign").hidden) return;
  if (event.target.closest("button, input, textarea, select")) return;
  event.preventDefault();
  toggleRecording();
});

/* ---------- Nói -> Ký ---------- */
const player = $("player");
let playlist = [];      // [{ video, chip }]
let position = 0;

function playAt(index) {
  if (index >= playlist.length) return;
  position = index;
  playlist.forEach((item, i) => item.chip && item.chip.classList.toggle("current", i === index));
  const item = playlist[index];
  $("player-empty").hidden = true;
  $("player-title").textContent = `Ký hiệu: ${item.word}`;
  $("replay-button").disabled = false;
  player.src = item.video;
  player.playbackRate = Number($("speed").value);
  player.play().catch(() => {});  // trình duyệt chặn tự phát: người dùng bấm nút play
}

player.addEventListener("ended", () => playAt(position + 1));
player.addEventListener("loadedmetadata", () => { player.playbackRate = Number($("speed").value); });
$("speed").addEventListener("change", () => { player.playbackRate = Number($("speed").value); });
$("replay-button").addEventListener("click", () => playAt(0));

$("translate-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData();
  form.append("text", $("text-input").value.trim());
  try {
    const { parts } = await (await request("/api/translate", { method: "POST", body: form })).json();
    playlist = [];
    $("parts").replaceChildren(...parts.map((part) => {
      const chip = element("li", part.video ? "chip" : "chip unknown", part.word || part.text);
      if (part.video) playlist.push({ word: part.word, video: part.video, chip });
      else chip.textContent += " (chưa có ký hiệu)";
      return chip;
    }));
    if (playlist.length) {
      setStatus("text-status", `${playlist.length} ký hiệu, phát lần lượt.`);
      playAt(0);
    } else {
      setStatus("text-status", "Câu này chưa có từ nào trong bộ từ vựng.", true);
    }
  } catch (error) {
    setStatus("text-status", error.message, true);
  }
});

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SpeechRecognition) {
  $("mic-button").disabled = true;
  $("mic-hint").textContent = "Trình duyệt này không hỗ trợ nhận giọng nói. Hãy gõ câu, hoặc dùng Chrome hay Safari.";
} else {
  const recognizer = new SpeechRecognition();
  recognizer.lang = "vi-VN";
  recognizer.addEventListener("result", (event) => {
    $("text-input").value = event.results[0][0].transcript;
    $("translate-form").requestSubmit();
  });
  recognizer.addEventListener("error", () => setStatus("text-status", "Không nghe được. Kiểm tra quyền micro và kết nối mạng.", true));
  recognizer.addEventListener("end", () => { $("mic-button").textContent = "Nói vào micro"; $("mic-button").disabled = false; });
  $("mic-button").addEventListener("click", () => {
    recognizer.start();
    $("mic-button").textContent = "Đang nghe…";
    $("mic-button").disabled = true;
    setStatus("text-status", "Đang nghe, hãy nói một câu.");
  });
}

/* ---------- Từ vựng ---------- */
async function loadVocab() {
  try {
    const data = await (await request("/api/vocab")).json();
    $("model-warning").hidden = data.model_ready;
    $("vocab-groups").replaceChildren(...data.groups.flatMap((group) => {
      const list = element("div", "chips");
      for (const { word, video } of group.words) {
        const button = element("button", "chip-button", word);
        button.type = "button";
        button.disabled = !video;
        if (!video) button.title = "Chưa có video mẫu";
        button.addEventListener("click", () => {
          showTab($("tab-text"));
          $("parts").replaceChildren();
          setStatus("text-status", "");
          playlist = [{ word, video }];
          playAt(0);
          $("player-title").scrollIntoView({ block: "nearest" });
        });
        list.append(button);
      }
      return [element("h3", "", group.name), list];
    }));
  } catch (error) {
    $("vocab-groups").textContent = error.message;
  }
}

renderSentence();
loadVocab();
