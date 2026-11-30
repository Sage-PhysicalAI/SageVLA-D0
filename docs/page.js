const themeButton = document.querySelector(".theme");
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  themeButton.textContent = dark ? "☀" : "☾";
  themeButton.setAttribute("aria-label", dark ? "Use light theme" : "Use dark theme");
}
let dark = false;
try { dark = localStorage.getItem("sagevla-d0-theme") === "dark"; } catch {}
setTheme(dark);
themeButton.hidden = false;
themeButton.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme !== "dark";
  setTheme(next);
  try { localStorage.setItem("sagevla-d0-theme", next ? "dark" : "light"); } catch {}
});

const entries = document.querySelectorAll(".benchmark-detail");
const dialog = document.createElement("dialog");
if (typeof dialog.showModal === "function") {
  dialog.className = "result-dialog";
  dialog.setAttribute("aria-labelledby", "benchmark-title");
  dialog.innerHTML = '<div class="dialog-head"><h2 id="benchmark-title"></h2><button type="button" aria-label="Close comparison table">×</button></div><div class="dialog-body"></div>';
  document.body.append(dialog);
  const closeButton = dialog.querySelector("button");
  closeButton.addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", event => {
    if (event.target === dialog) {
      const rect = dialog.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right ||
          event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
    }
  });
  let opener;
  dialog.addEventListener("close", () => opener?.focus());
  for (const entry of entries) {
    const link = document.querySelector('.benchmark-list a[href="#' + entry.id + '"]');
    const row = link.closest("tr");
    entry.hidden = true;
    row.classList.add("clickable");
    link.setAttribute("aria-haspopup", "dialog");
    row.addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      opener = link;
      dialog.querySelector("h2").textContent = entry.querySelector("summary").textContent;
      dialog.querySelector(".dialog-body").replaceChildren(
        entry.querySelector("p").cloneNode(true), entry.querySelector(".table-pan").cloneNode(true)
      );
      dialog.showModal();
      closeButton.focus();
    });
    // Follow a shared table URL even when it is opened in a fresh tab.
    if (location.hash === "#" + entry.id) link.click();
  }
}

const citation = document.getElementById("citation-entry");
const copyButton = document.getElementById("copy-citation");
const copyStatus = document.getElementById("citation-status");
copyButton.hidden = false;
copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copyStatus.textContent = "Copied.";
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(citation);
    copyStatus.textContent = document.execCommand("copy") ? "Copied." : "Text selected. Use your browser’s Copy command.";
  }
});
