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

  // Mark inline MathJax formulas that are wider than their parent so they scroll
  // inside the article column instead of widening the whole page.
  function fitMath() {
    var nodes = document.querySelectorAll('.article-body mjx-container:not([display="true"])');
    for (var i = 0; i < nodes.length; i++) {
      var el = nodes[i];
      el.classList.remove('math-scroll');
      var parent = el.parentElement;
      if (!parent) continue;
      var style = window.getComputedStyle(parent);
      var avail = parent.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
      if (el.getBoundingClientRect().width > avail + 1) el.classList.add('math-scroll');
    }
  }

  var resizeTimer;
  function queueMathFit() {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(fitMath, 150);
  }

  if (document.querySelector('.article-body')) {
    (function startMathFit() {
      if (window.MathJax && MathJax.startup && MathJax.startup.promise) {
        MathJax.startup.promise.then(fitMath);
      } else if (document.readyState !== 'complete') {
        window.addEventListener('load', startMathFit, { once: true });
      }
    })();
    window.addEventListener('resize', queueMathFit);
  }
  sync();
})();
