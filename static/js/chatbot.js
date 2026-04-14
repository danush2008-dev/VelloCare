const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const chatMessages = document.getElementById("chatMessages");

function appendBubble(type, text, timestamp) {
    const bubble = document.createElement("div");
    bubble.className = `bubble ${type}`;
    bubble.innerHTML = `<div>${text}</div><span>${timestamp}</span>`;
    chatMessages.appendChild(bubble);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

function createTypingBubble() {
    const bubble = document.createElement("div");
    bubble.className = "bubble bot typing";
    bubble.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div><span>typing...</span>`;
    chatMessages.appendChild(bubble);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return bubble;
}

function splitIntoChunks(text) {
    const chunks = [];
    const sentences = text.match(/[^.!?]+[.!?]*/g) || [text];
    sentences.forEach((sentence) => {
        const trimmed = sentence.trim();
        if (!trimmed) return;
        if (trimmed.length <= 80) {
            chunks.push(trimmed);
            return;
        }
        for (let i = 0; i < trimmed.length; i += 75) {
            chunks.push(trimmed.slice(i, i + 75));
        }
    });
    return chunks.length > 0 ? chunks : [text];
}

async function revealBotMessage(text, timestamp) {
    const typingBubble = createTypingBubble();
    const baseDelay = Math.min(Math.max(text.length * 14, 500), 1800);
    await sleep(baseDelay);

    typingBubble.remove();

    const bubble = document.createElement("div");
    bubble.className = "bubble bot";
    bubble.innerHTML = `<div class="bot-stream"></div><span>${timestamp}</span>`;
    chatMessages.appendChild(bubble);

    const content = bubble.querySelector(".bot-stream");
    const chunks = splitIntoChunks(text);
    for (let i = 0; i < chunks.length; i += 1) {
        const nextPart = (i === 0 ? "" : " ") + chunks[i];
        content.textContent += nextPart;
        chatMessages.scrollTop = chatMessages.scrollHeight;
        await sleep(Math.min(420, Math.max(120, chunks[i].length * 9)));
    }
}

chatMessages.scrollTop = chatMessages.scrollHeight;

chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = chatInput.value.trim();
    if (!message) return;
    chatInput.disabled = true;
    const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    appendBubble("user", message, time);
    chatInput.value = "";

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message }),
        });
        const data = await response.json();
        await revealBotMessage(data.bot_message || "I am here with you.", data.timestamp || time);
    } catch (_error) {
        appendBubble("bot", "Sorry, I had trouble replying. Please try again.", time);
    } finally {
        chatInput.disabled = false;
        chatInput.focus();
    }
});
