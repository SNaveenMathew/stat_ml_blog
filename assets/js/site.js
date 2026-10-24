(function () {
  var root = document.documentElement;
  var query = window.matchMedia('(prefers-color-scheme: dark)');
  var toggle = document.querySelector('.theme-toggle');

  function isDark() {
    var t = root.getAttribute('data-theme');
    return t ? t === 'dark' : query.matches;
  }

  function sync() {
    if (toggle) toggle.setAttribute('aria-label', isDark() ? 'Switch to light theme' : 'Switch to dark theme');
    // keep the utterances comment widget in step with the page
    var frame = document.querySelector('iframe.utterances-frame');
    if (frame && frame.contentWindow) {
      frame.contentWindow.postMessage(
        { type: 'set-theme', theme: isDark() ? 'github-dark' : 'github-light' },
        'https://utteranc.es'
      );
    }
  }

  if (toggle) {
    toggle.addEventListener('click', function () {
      var next = isDark() ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('theme', next); } catch (e) {}
      sync();
    });
  }
  if (query.addEventListener) query.addEventListener('change', sync);
  sync();
})();
