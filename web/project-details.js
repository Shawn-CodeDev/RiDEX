(() => {
  const count = document.getElementById('github-star-count');
  fetch('https://api.github.com/repos/Shawn-CodeDev/RiDEX')
    .then(response => response.ok ? response.json() : null)
    .then(repo => {
      if (!Number.isSafeInteger(repo?.stargazers_count) || repo.stargazers_count < 0) return;
      count.textContent = new Intl.NumberFormat('en-US').format(repo.stargazers_count);
      count.closest('.star-metric').title = 'GitHub stars';
    })
    .catch(() => {});

  if (!navigator.clipboard) return;
  document.querySelectorAll('.guide-code').forEach(block => {
    const toolbar = document.createElement('div');
    toolbar.className = 'guide-code-toolbar';
    const label = document.createElement('span');
    label.textContent = 'Shell';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy-command';
    button.textContent = 'Copy';
    let timer;
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(block.querySelector('code').textContent);
        button.textContent = 'Copied';
      } catch {
        button.textContent = 'Copy unavailable';
      }
      clearTimeout(timer);
      timer = setTimeout(() => { button.textContent = 'Copy'; }, 1700);
    });
    toolbar.append(label, button);
    block.prepend(toolbar);
  });
})();
