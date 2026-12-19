// Progressive enhancement only: every rule is enforced again on the server.
(function () {
  var toggle = document.querySelector('.navtoggle'), nav = document.getElementById('mainnav');
  if (toggle && nav) toggle.addEventListener('click', function () {
    var open = nav.classList.toggle('open'); toggle.setAttribute('aria-expanded', open);
  });
  // live final-mark calculation + range validation for CAT (0-40) / SA (0-60)
  document.querySelectorAll('tr[data-row]').forEach(function (row) {
    var marks = row.querySelectorAll('input.mark'), out = row.querySelector('[data-final]');
    function update() {
      var total = 0, complete = true;
      marks.forEach(function (m) {
        var v = m.value === '' ? NaN : Number(m.value), max = Number(m.dataset.max);
        var bad = m.value !== '' && (isNaN(v) || v < 0 || v > max);
        m.classList.toggle('invalid', bad);
        m.setCustomValidity(bad ? 'Must be between 0 and ' + max : '');
        if (isNaN(v) || bad) complete = false; else total += v;
      });
      if (out && marks.length) out.textContent = complete ? total.toFixed(1) : '-';
    }
    marks.forEach(function (m) { m.addEventListener('input', update); });
    update();
  });
  document.querySelectorAll('[data-confirm]').forEach(function (b) {
    b.addEventListener('click', function (e) { if (!window.confirm(b.dataset.confirm)) e.preventDefault(); });
  });
  document.querySelectorAll('[data-select-all]').forEach(function (b) {
    b.addEventListener('click', function () {
      document.querySelectorAll('input[name="' + b.dataset.selectAll + '"][data-eligible]').forEach(function (c) { c.checked = true; });
    });
  });
})();
