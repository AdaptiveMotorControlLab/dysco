const themeButtons = document.querySelectorAll("[data-theme-choice]");
const themedSources = document.querySelectorAll("picture source[data-dark]");
const figureLinks = document.querySelectorAll("a[data-dark-href]");

function applyTheme(theme) {
  const dark = theme === "dark";
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = dark ? "#0c0c16" : "#ffffff";
  for (const source of themedSources) source.media = dark ? "all" : "not all";
  for (const link of figureLinks) link.href = dark ? link.dataset.darkHref : link.dataset.lightHref;
  for (const button of themeButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.themeChoice === theme));
  }
  document.dispatchEvent(new Event("dysco-theme"));
}

applyTheme(document.documentElement.dataset.theme);
document.querySelector(".themes").hidden = false;
for (const button of themeButtons) {
  button.addEventListener("click", () => {
    const choice = button.dataset.themeChoice;
    applyTheme(choice);
    try { localStorage.setItem("dysco-theme", choice); } catch {}
  });
}

const copy = document.getElementById("copy");
if (navigator.clipboard) {
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    const citation = document.getElementById("bibtex");
    try {
      await navigator.clipboard.writeText(citation.textContent);
      copy.textContent = "Copied";
      document.getElementById("copy-status").textContent = "Citation copied.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(citation);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      copy.textContent = "Citation selected";
    }
  });
}
