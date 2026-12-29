// Light from 7 AM to 6 PM on the visitor's own clock, and dark otherwise. This runs before the page is
// drawn, so it never flashes in the wrong colors. A file of its own, since nginx.conf forbids inline scripts.
const hour = new Date().getHours();
if (hour >= 7 && hour < 18) document.documentElement.dataset.theme = "light";
