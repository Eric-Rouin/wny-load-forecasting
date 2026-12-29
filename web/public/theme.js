// The page is dark unless the visitor chose light mode. This runs before the page is drawn, so
// it never flashes in the wrong colors. A file of its own, since nginx.conf forbids inline scripts.
try {
  if (localStorage.getItem("theme") === "light") document.documentElement.dataset.theme = "light";
} catch {
  // Storage can be blocked. The button still works, it just isn't remembered.
}
