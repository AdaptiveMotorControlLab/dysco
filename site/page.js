const system = document.getElementById("system");
system.disabled = false;
system.addEventListener("change", () => {
  for (const kind of ["reference", "recovered"]) {
    const image = document.getElementById(kind);
    image.src = `assets/${system.value}-${kind}.webp`;
    image.alt = `${kind === "reference" ? "Ground-truth" : "Affine-aligned recovered"} ${system.selectedOptions[0].text} trajectories`;
  }
});

const theme = document.getElementById("theme");
function setTheme(value) {
  document.documentElement.dataset.theme = value;
  theme.textContent = value === "dark" ? "Light theme" : "Dark theme";
}
let preference;
try { preference = localStorage.getItem("dysco-theme"); } catch {}
setTheme(preference || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
theme.hidden = false;
theme.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(next);
  try { localStorage.setItem("dysco-theme", next); } catch {}
});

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
