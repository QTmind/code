const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const chatLog = document.querySelector("#chat-log");
const examples = document.querySelector("#examples");
const clearButton = document.querySelector("#clear-chat");
const documentInput = document.querySelector("#document-input");
const documentList = document.querySelector("#document-list");
const documentCount = document.querySelector("#document-count");
const uploadStatus = document.querySelector("#upload-status");

let loadingIndicator = null;

function scrollToLatest() {
    chatLog.scrollTop = chatLog.scrollHeight;
}

function createMessage(role, text) {
    const article = document.createElement("article");
    article.className = `message message--${role}`;

    if (role === "bot") {
        const avatar = document.createElement("div");
        avatar.className = "avatar";
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = "SG";
        article.append(avatar);
    }

    const content = document.createElement("div");
    content.className = "message-content";

    if (role === "bot") {
        const sender = document.createElement("p");
        sender.className = "sender";
        sender.textContent = "SMS Guard";
        content.append(sender);
    }

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    const paragraph = document.createElement("p");
    paragraph.textContent = text;
    bubble.append(paragraph);
    content.append(bubble);
    article.append(content);
    chatLog.append(article);
    scrollToLatest();
    return article;
}

function createResultMessage(result) {
    const isSpam = result.label === "spam";
    const percent = Math.min(100, Math.max(0, result.spam_probability * 100));
    const article = createMessage(
        "bot",
        isSpam
            ? "This message shows signs of spam. Avoid links, replies, or sharing personal information."
            : "This message looks legitimate based on the words it contains."
    );
    const bubble = article.querySelector(".bubble");
    bubble.classList.add("result", isSpam ? "result--spam" : "result--ham");

    const heading = document.createElement("div");
    heading.className = "result-heading";
    const title = document.createElement("strong");
    title.textContent = isSpam ? "Likely spam" : "Likely legitimate";
    const badge = document.createElement("span");
    badge.className = "result-badge";
    badge.textContent = isSpam ? "SPAM" : "HAM";
    heading.append(title, badge);
    bubble.prepend(heading);

    const track = document.createElement("div");
    track.className = "probability-track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("div");
    fill.className = "probability-fill";
    fill.style.width = `${percent}%`;
    track.append(fill);

    const label = document.createElement("small");
    label.className = "probability-label";
    label.textContent = `${percent.toFixed(1)}% estimated spam probability`;
    bubble.append(track, label);
}

function showLoading() {
    const article = document.createElement("article");
    article.className = "message message--bot";
    article.setAttribute("aria-label", "Analyzing message");
    article.innerHTML = `
        <div class="avatar" aria-hidden="true">SG</div>
        <div class="message-content">
            <p class="sender">SMS Guard</p>
            <div class="bubble typing" aria-hidden="true"><span></span><span></span><span></span></div>
        </div>`;
    chatLog.append(article);
    loadingIndicator = article;
    sendButton.disabled = true;
    chatLog.setAttribute("aria-busy", "true");
    scrollToLatest();
}

function hideLoading() {
    loadingIndicator?.remove();
    loadingIndicator = null;
    sendButton.disabled = false;
    chatLog.setAttribute("aria-busy", "false");
}

function resizeInput() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
}

async function classifyMessage(message) {
    showLoading();
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message }),
        });
        const result = await response.json();
        if (!response.ok) {
            throw new Error("The message could not be validated.");
        }
        createResultMessage(result);
    } catch (error) {
        const article = createMessage(
            "bot",
            "I couldn’t analyze that message. Check that the server is running, then try again."
        );
        article.classList.add("message--error");
    } finally {
        hideLoading();
        input.focus();
    }
}

form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (loadingIndicator) return;

    const message = input.value.trim();
    if (!message) {
        input.setCustomValidity("Enter an SMS message to classify.");
        input.reportValidity();
        return;
    }

    input.setCustomValidity("");
    createMessage("user", message);
    input.value = "";
    resizeInput();
    examples.hidden = true;
    classifyMessage(message);
});

input.addEventListener("input", () => {
    input.setCustomValidity("");
    resizeInput();
});

input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        form.requestSubmit();
    }
});

document.querySelectorAll(".example-button").forEach((button) => {
    button.addEventListener("click", () => {
        input.value = button.dataset.message;
        form.requestSubmit();
    });
});

clearButton.addEventListener("click", () => {
    if (loadingIndicator) return;
    chatLog.replaceChildren();
    createMessage(
        "bot",
        "Chat cleared. Paste another SMS message and I’ll check it for signs of spam."
    );
    examples.hidden = false;
    input.value = "";
    resizeInput();
    input.focus();
});

function formatFileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function renderDocuments(documents) {
    documentList.replaceChildren();
    documentCount.textContent = documents.length;

    if (!documents.length) {
        const empty = document.createElement("li");
        empty.className = "document-empty";
        empty.textContent = "No documents uploaded yet.";
        documentList.append(empty);
        return;
    }

    documents.forEach((documentRecord) => {
        const item = document.createElement("li");
        const name = document.createElement("span");
        name.className = "document-name";
        name.textContent = documentRecord.filename;
        name.title = documentRecord.filename;
        const size = document.createElement("span");
        size.className = "document-size";
        size.textContent = formatFileSize(documentRecord.size);
        item.append(name, size);
        documentList.append(item);
    });
}

function setUploadStatus(message, isError = false) {
    uploadStatus.textContent = message;
    uploadStatus.classList.toggle("upload-status--error", isError);
}

async function loadDocuments() {
    try {
        const response = await fetch("/documents");
        if (!response.ok) throw new Error("Could not load documents.");
        renderDocuments(await response.json());
    } catch (error) {
        setUploadStatus("The document library could not be loaded.", true);
    }
}

documentInput.addEventListener("change", async () => {
    const file = documentInput.files[0];
    if (!file) return;

    if (file.size > 5 * 1024 * 1024) {
        setUploadStatus("Document exceeds the 5 MB limit.", true);
        documentInput.value = "";
        return;
    }

    const data = new FormData();
    data.append("file", file);
    setUploadStatus(`Uploading ${file.name}…`);

    try {
        const response = await fetch("/documents", { method: "POST", body: data });
        const result = await response.json();
        if (!response.ok) {
            throw new Error(result.detail || "The document could not be uploaded.");
        }
        setUploadStatus(`${result.filename} uploaded successfully.`);
        await loadDocuments();
    } catch (error) {
        setUploadStatus(error.message || "The document could not be uploaded.", true);
    } finally {
        documentInput.value = "";
    }
});

renderDocuments([]);
loadDocuments();
input.focus();
