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

const evidenceText = {
  decoding: "For a quadratic readout, adding the learned field to the neural state raises held-out single-trial velocity R² from 0.545 to 0.649. With a linear readout, it rises from 0.267 to 0.402.",
  rotation: "A two-dimensional plane in the six-dimensional neural state rotates at 0.83 Hz. The off-diagonal coefficients −4.67 and +5.59 drive the rotation.",
  views: "Under resampled Gaussian noise, going from one to four views raises mean Lorenz field recovery from 0.748 to 0.828. The curves summarize peak validation scores across three fits.",
  baselines: "The largest advantage in vector-field recovery appears under Poisson observations. Compare outlined state scores and filled field scores across DCL, SINDy-AE, RP-GSSM and DYSCO."
};
function showEvidence(key) {
  document.getElementById("result-text").textContent = evidenceText[key];
  for (const item of document.querySelectorAll("[data-evidence]")) item.hidden = item.dataset.evidence !== key;
  for (const button of document.querySelectorAll("[data-result]")) {
    button.setAttribute("aria-pressed", String(button.dataset.result === key));
  }
}
for (const b of document.querySelectorAll("[data-result]")) b.addEventListener("click", () => showEvidence(b.dataset.result));
document.getElementById("result-choices").hidden = false;
showEvidence("decoding");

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
