const API_BASE = 'http://127.0.0.1:8000';

const uploadForm = document.getElementById('upload-form');
const docFileInput = document.getElementById('doc-file');
const uploadBtn = document.getElementById('upload-btn');
const uploadStatus = document.getElementById('upload-status');
const docsList = document.getElementById('docs-list');
const docsEmpty = document.getElementById('docs-empty');

const askForm = document.getElementById('ask-form');
const questionInput = document.getElementById('question-input');
const topkSelect = document.getElementById('topk-select');
const askBtn = document.getElementById('ask-btn');
const errorBox = document.getElementById('error-box');
const answerPanel = document.getElementById('answer-panel');

async function loadDocuments() {
  try {
    const res = await fetch(`${API_BASE}/api/documents`);
    if (!res.ok) return;
    const docs = await res.json();

    docsList.innerHTML = '';
    if (docs.length === 0) {
      docsEmpty.classList.remove('hidden');
      return;
    }
    docsEmpty.classList.add('hidden');

    docs.forEach((doc) => {
      const li = document.createElement('li');
      li.className = 'doc-item';
      li.innerHTML = `
        <div class="doc-meta">
          <span class="doc-name" title="${doc.filename}">${doc.filename}</span>
          <span class="doc-chunks">${doc.chunk_count} vector chunks</span>
        </div>
        <button type="button" class="del-btn" data-id="${doc.id}">Delete</button>
      `;
      docsList.appendChild(li);
    });

    document.querySelectorAll('.del-btn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-id');
        await fetch(`${API_BASE}/api/documents/${id}`, { method: 'DELETE' });
        loadDocuments();
      });
    });
  } catch {
    // Backend not yet reachable
  }
}

document.getElementById('refresh-docs-btn').addEventListener('click', loadDocuments);

uploadForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  errorBox.classList.add('hidden');
  uploadStatus.classList.add('hidden');

  const file = docFileInput.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append('file', file);

  uploadBtn.disabled = true;
  uploadBtn.textContent = 'Chunking & Embedding...';

  try {
    const res = await fetch(`${API_BASE}/api/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Upload error (${res.status})`);
    }

    const doc = await res.json();
    uploadStatus.textContent = `Indexed "${doc.filename}" (${doc.chunk_count} chunks)`;
    uploadStatus.classList.remove('hidden');
    docFileInput.value = '';
    loadDocuments();
  } catch (err) {
    errorBox.textContent = err instanceof Error ? err.message : 'Upload failed.';
    errorBox.classList.remove('hidden');
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = 'Index Document';
  }
});

askForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  errorBox.classList.add('hidden');

  const question = questionInput.value.trim();
  if (question.length < 3) return;

  askBtn.disabled = true;
  askBtn.textContent = 'Retrieving & Synthesizing...';

  try {
    const res = await fetch(`${API_BASE}/api/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        top_k: Number(topkSelect.value),
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Query error (${res.status})`);
    }

    const data = await res.json();
    renderAnswer(data);
  } catch (err) {
    errorBox.textContent = err instanceof Error ? err.message : 'Query failed.';
    errorBox.classList.remove('hidden');
  } finally {
    askBtn.disabled = false;
    askBtn.textContent = 'Ask with Citations';
  }
});

function renderAnswer(data) {
  const { result, sources } = data;

  const badge = document.getElementById('grounding-badge');
  badge.className = `ground-pill ${result.found_in_docs ? 'YES' : 'NO'}`;
  badge.textContent = result.found_in_docs ? 'GROUNDED IN DOCS' : 'NOT FOUND IN DOCS';

  document.getElementById('answer-text').textContent = result.answer;

  const citList = document.getElementById('citations-list');
  citList.innerHTML = '';
  if (!result.citations || result.citations.length === 0) {
    citList.innerHTML = '<li class="muted-text">No document citations matched this query.</li>';
  } else {
    result.citations.forEach((cit) => {
      const li = document.createElement('li');
      li.textContent = cit;
      citList.appendChild(li);
    });
  }

  const sourcesContainer = document.getElementById('sources-container');
  sourcesContainer.innerHTML = '';
  sources.forEach((src) => {
    const div = document.createElement('div');
    div.className = 'source-card';
    const pct = Math.round(src.similarity * 100);
    div.innerHTML = `
      <div class="source-top">
        <span>${src.filename} — Page ${src.page_num} (Chunk ${src.chunk_index})</span>
        <span>Similarity: ${pct}%</span>
      </div>
      <p class="source-excerpt">${src.excerpt}</p>
    `;
    sourcesContainer.appendChild(div);
  });

  answerPanel.classList.remove('hidden');
}

loadDocuments();