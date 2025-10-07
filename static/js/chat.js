async function sendMessage() {
    const input = document.getElementById("userInput");
    const message = input.value;
    input.value = "";

    const messagesDiv = document.getElementById("messages")
    messagesDiv.innerHTML += `<div class="user">Você: ${message}</div>`;

    const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message })
    });

    const data = await response.json();
    messagesDiv.innerHTML += `<div class="bot">IA: ${data.reply}</div>`
}