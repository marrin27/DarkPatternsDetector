// extension_chrome/popup.js

document.getElementById("scan").addEventListener("click", () => {
  document.getElementById("status").innerText = "Ejecutando escaneo...";

  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const tabId = tabs[0].id;
    chrome.scripting.executeScript({
      target: { tabId: tabId },
      files: ["content.js"]
    }, () => {
      document.getElementById("status").innerText = "✓ Detección completada.";
    });
  });
});
