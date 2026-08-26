const form = document.getElementById('upload-form');
const fileInput = document.getElementById('image-input');
const preview = document.getElementById('preview');
const results = document.getElementById('results');

form.addEventListener('submit', async function (event) {
  event.preventDefault(); // stop the page from reloading

  const file = fileInput.files[0]; // the file the user picked

  if (!file) {
    alert('Please choose an image first.');
    return;
  }

  // Show a preview of the chosen image
  const imageUrl = URL.createObjectURL(file);
  preview.innerHTML = `<img src="${imageUrl}" alt="Uploaded preview" />`;

  results.innerHTML = 'Analyzing...';

  // Package the file so it can be sent in an HTTP request
  const formData = new FormData();
  formData.append('file', file);

  try {
    const response = await fetch('http://127.0.0.1:8000/analyze', {
      method: 'POST',
      body: formData,
    });

  const data = await response.json();
console.log('Server response:', data);

if (data.is_clothing) {
  let html = `
    <p style="color: green;"><strong>✅ This looks like clothing!</strong></p>
    <p><strong>Detected as:</strong> ${data.top_label}</p>
    <p><strong>Confidence:</strong> ${(data.confidence * 100).toFixed(1)}%</p>
    <h3>Similar items:</h3>
    <div class="results-grid">
  `;

  data.similar_items.forEach(function (item) {
    html += `
      <div class="result-card">
        <img src="${item.image_url}" alt="${item.category}" />
        <p>${item.category}</p>
        <p class="score">${(item.similarity * 100).toFixed(0)}% match</p>
      </div>
    `;
  });

  html += `</div>`;
  results.innerHTML = html;
} else {
  results.innerHTML = `
    <p style="color: red;"><strong>❌ This doesn't look like a clothing item.</strong></p>
    <p><strong>Detected as:</strong> ${data.top_label}</p>
    <p>Please upload a photo of a clothing item instead.</p>
  `;
}
  } catch (error) {
    console.error('Upload failed:', error);
    results.innerHTML = 'Something went wrong contacting the server.';
  }
});