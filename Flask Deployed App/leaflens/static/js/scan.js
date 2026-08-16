/* LeafLens scan page: drag-and-drop, preview, camera capture, submit overlay. */
(function () {
  var dropzone   = document.getElementById('dropzone');
  var fileInput  = document.getElementById('fileInput');
  var placeholder= document.getElementById('placeholder');
  var preview    = document.getElementById('preview');
  var previewImg = document.getElementById('previewImg');
  var fileMeta   = document.getElementById('fileMeta');
  var submitBtn  = document.getElementById('submitBtn');
  var form       = document.getElementById('scanForm');
  var overlay    = document.getElementById('overlay');

  var cameraBox  = document.getElementById('cameraBox');
  var video      = document.getElementById('video');
  var stream     = null;

  function setFile(file) {
    var dt = new DataTransfer();
    dt.items.add(file);
    fileInput.files = dt.files;

    var reader = new FileReader();
    reader.onload = function (e) {
      previewImg.src = e.target.result;
      fileMeta.textContent = file.name + ' · ' + (file.size / 1024).toFixed(0) + ' KB';
      placeholder.style.display = 'none';
      preview.style.display = 'block';
      submitBtn.disabled = false;
    };
    reader.readAsDataURL(file);
    closeCamera();
  }

  document.getElementById('browseBtn').addEventListener('click', function () { fileInput.click(); });
  fileInput.addEventListener('change', function () { if (fileInput.files[0]) setFile(fileInput.files[0]); });

  document.getElementById('clearBtn').addEventListener('click', function () {
    fileInput.value = '';
    preview.style.display = 'none';
    placeholder.style.display = 'block';
    submitBtn.disabled = true;
  });

  // Drag & drop
  ['dragenter', 'dragover'].forEach(function (ev) {
    dropzone.addEventListener(ev, function (e) { e.preventDefault(); dropzone.classList.add('drag'); });
  });
  ['dragleave', 'drop'].forEach(function (ev) {
    dropzone.addEventListener(ev, function (e) { e.preventDefault(); dropzone.classList.remove('drag'); });
  });
  dropzone.addEventListener('drop', function (e) {
    var file = e.dataTransfer.files[0];
    if (file && file.type.indexOf('image/') === 0) setFile(file);
  });

  // Camera
  document.getElementById('cameraBtn').addEventListener('click', function () {
    cameraBox.style.display = 'block';
    navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })
      .then(function (s) { stream = s; video.srcObject = s; })
      .catch(function (err) { alert('Camera unavailable: ' + err.message); cameraBox.style.display = 'none'; });
  });
  document.getElementById('cameraCloseBtn').addEventListener('click', closeCamera);
  document.getElementById('captureBtn').addEventListener('click', function () {
    var canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(function (blob) {
      setFile(new File([blob], 'capture.jpg', { type: 'image/jpeg' }));
    }, 'image/jpeg');
  });

  function closeCamera() {
    if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
    cameraBox.style.display = 'none';
  }

  form.addEventListener('submit', function () { overlay.classList.add('show'); });
})();
