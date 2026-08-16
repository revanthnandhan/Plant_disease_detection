/* LeafLens result page: confidence meter, advisory parser, chat. */
(function () {
  // --- Animate the confidence meter ---
  var fill = document.querySelector('.meter > span');
  if (fill) {
    setTimeout(function () { fill.style.width = fill.getAttribute('data-target') + '%'; }, 150);
  }

  // --- Parse the AI advisory into four cards ---
  var dataEl = document.getElementById('advisoryData');
  if (dataEl) {
    var raw = JSON.parse(dataEl.textContent);
    var sections = [
      { key: 'IMMEDIATE ACTIONS',         icon: 'fa-bolt',                 color: 'var(--clay)' },
      { key: 'TREATMENT PLAN',            icon: 'fa-prescription-bottle',  color: 'var(--green)' },
      { key: 'PREVENTION FOR NEXT SEASON',icon: 'fa-shield-halved',        color: 'var(--green)' },
      { key: 'WARNING SIGNS',             icon: 'fa-triangle-exclamation', color: 'var(--clay)' }
    ];
    var keys = sections.map(function (s) { return s.key; });
    var parts = {}, current = null;
    raw.split('\n').forEach(function (line) {
      var t = line.trim();
      var hit = keys.find(function (k) { return t.toUpperCase().indexOf(k) === 0; });
      if (hit) { current = hit; parts[hit] = []; }
      else if (current && t) { parts[current].push(t); }
    });

    var grid = document.getElementById('advisoryGrid');
    sections.forEach(function (s) {
      var text = (parts[s.key] || ['No information available.']).join('\n');
      var card = document.createElement('div');
      card.className = 'card advisory-card';
      card.innerHTML =
        '<h4 style="color:' + s.color + ';"><i class="fa-solid ' + s.icon + '"></i>' +
        s.key.charAt(0) + s.key.slice(1).toLowerCase() + '</h4>' +
        '<p>' + esc(text) + '</p>';
      grid.appendChild(card);
    });
  }

  // --- Chat ---
  var log   = document.getElementById('chatLog');
  var input = document.getElementById('chatInput');
  var send  = document.getElementById('chatSend');
  var errEl = document.getElementById('chatError');
  if (!send) return;

  function esc(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function bubble(role, text) {
    var empty = document.getElementById('chatEmpty');
    if (empty) empty.remove();
    var me = role === 'me';
    var row = document.createElement('div');
    row.className = 'bubble-row' + (me ? ' me' : '');
    row.innerHTML =
      '<div class="avatar ' + (me ? 'me' : 'bot') + '"><i class="fa-solid ' + (me ? 'fa-user' : 'fa-robot') + '"></i></div>' +
      '<div class="bubble">' + esc(text) + '</div>';
    log.appendChild(row);
    log.scrollTop = log.scrollHeight;
  }

  function ask() {
    var msg = input.value.trim();
    if (!msg) return;
    input.value = '';
    send.disabled = true;
    errEl.style.display = 'none';
    bubble('me', msg);

    var thinking = document.createElement('div');
    thinking.className = 'chat-empty';
    thinking.id = 'thinking';
    thinking.textContent = 'Advisor is thinking…';
    log.appendChild(thinking);
    log.scrollTop = log.scrollHeight;

    fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg })
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        var t = document.getElementById('thinking'); if (t) t.remove();
        if (data.error) { errEl.textContent = data.error; errEl.style.display = 'block'; }
        else bubble('bot', data.response);
      })
      .catch(function () {
        var t = document.getElementById('thinking'); if (t) t.remove();
        errEl.textContent = 'Network error. Please try again.';
        errEl.style.display = 'block';
      })
      .finally(function () { send.disabled = false; });
  }

  send.addEventListener('click', ask);
  input.addEventListener('keypress', function (e) { if (e.key === 'Enter') ask(); });
})();
