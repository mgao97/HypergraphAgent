(() => {
  let locale;
  try { locale = localStorage.getItem('hyperagent-docs-preferred-locale'); } catch {}
  if (locale !== 'zh' && locale !== 'en') locale = 'en';
  location.replace('/' + locale + '/' + location.hash);
})();
