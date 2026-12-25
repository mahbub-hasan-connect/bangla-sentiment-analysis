// The language and theme switches, and the character counter.
// Both choices are remembered in the browser.
(() => {
  const settings = window.pageSettings;
  const root = document.documentElement;
  const bengaliDigits = (text) => text.replace(/\d/g, (digit) => "০১২৩৪৫৬৭৮৯"[digit]);

  // Storage can be blocked, for example in a private window. The page still works then.
  const remember = (name, value) => {
    try { localStorage.setItem(name, value); } catch { /* not remembered */ }
  };
  const recall = (name) => {
    try { return localStorage.getItem(name); } catch { return null; }
  };

  const systemTheme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  const chosen = {
    language: recall("language") === "bn" ? "bn" : "en",
    theme: ["light", "dark"].includes(recall("theme")) ? recall("theme") : systemTheme,
  };

  function apply() {
    root.lang = chosen.language;
    root.dataset.theme = chosen.theme;
    document.body?.classList.toggle("dark", chosen.theme === "dark"); // for Gradio's own parts
    document.querySelectorAll("[data-setting]").forEach((button) => {
      const isOn = chosen[button.dataset.setting] === button.dataset.value;
      button.setAttribute("aria-pressed", String(isOn));
    });
    const box = document.querySelector("#comment textarea");
    if (box) box.placeholder = settings.placeholder[chosen.language];
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest?.("[data-setting]");
    if (!button) return;
    const { setting, value } = button.dataset;
    chosen[setting] = value;
    remember(setting, value);
    apply();
  });

  window.characterCount = (comment) => {
    const count = `${(comment || "").length} / ${settings.maxCharacters}`;
    return `<span class="lang-en">${count}</span><span class="lang-bn">${bengaliDigits(count)}</span>`;
  };

  // Gradio builds the page after this script runs, so apply the choices again
  // once the switches and the text box exist.
  apply();
  const observer = new MutationObserver(() => {
    if (document.querySelector("#comment textarea") && document.querySelector("[data-setting]")) {
      observer.disconnect();
      apply();
    }
  });
  observer.observe(root, { childList: true, subtree: true });
})();
