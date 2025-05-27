// extension_chrome/content.js

(async () => {
  // === Esperar a que el DOM esté cargado ===
  if (document.readyState !== "complete") {
    await new Promise(resolve => window.addEventListener("load", resolve));
  }

  // === Cargar html2canvas si no está ===
  if (typeof html2canvas === 'undefined') {
    const script = document.createElement('script');
    script.src = 'https://cdnjs.cloudflare.com/ajax/libs/html2canvas/1.4.1/html2canvas.min.js';
    document.head.appendChild(script);
    await new Promise(resolve => script.onload = resolve);
  }

  // === Capturar imagen de la página ===
  const canvas = await html2canvas(document.body, { useCORS: true });
  const base64Image = canvas.toDataURL("image/png");

  // === Extraer texto del DOM ===
  const visibleText = document.body.innerText;

  // === Enviar al backend ===
  const response = await fetch("http://localhost:8000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: base64Image, text: visibleText })
  });

  const data = await response.json();
  if (!data.predictions || !Array.isArray(data.predictions)) return;

  // === Dibujar overlays en la página ===
  data.predictions.forEach(pred => {
    const [x1, y1, x2, y2] = pred.box;
    const box = document.createElement("div");
    box.style.position = "absolute";
    box.style.left = `${x1}px`;
    box.style.top = `${y1}px`;
    box.style.width = `${x2 - x1}px`;
    box.style.height = `${y2 - y1}px`;
    box.style.border = "2px solid red";
    box.style.backgroundColor = "rgba(255, 0, 0, 0.1)";
    box.style.zIndex = 999999;
    box.style.pointerEvents = "none";
    box.title = `Clase ${pred.label} - Confianza ${(pred.score * 100).toFixed(1)}%`;
    document.body.appendChild(box);
  });
})();