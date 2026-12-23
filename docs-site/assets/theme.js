(() => {
  let theme;
  try { theme = localStorage.getItem('hyperagent-docs-theme'); } catch {}
  document.documentElement.dataset.theme = theme === 'dark' || (theme !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';
  const favicon = document.getElementById('site-favicon');
  if (favicon) favicon.href = `/assets/hyperagent-logo-${document.documentElement.dataset.theme}.jpg`;
})();
