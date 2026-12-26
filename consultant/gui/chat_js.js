let currentAssistantDiv = null;

// Complete stream received by the GUI.
let currentAssistantRawText = '';

// Independent snapshot received from the Python worker.
// null means the worker snapshot has not arrived yet.
let currentWorkerRawText = null;

window.appendUserMessage = function(text) {
    clearStatus();
    const container = document.getElementById('chat-container');
    const div = document.createElement('div');
    div.className = 'message user';
    div.innerText = text;
    container.appendChild(div);
    window.scrollTo(0, document.body.scrollHeight);
};

window.appendSystemMessage = function(text) {
    clearStatus();
    const container = document.getElementById('chat-container');
    const div = document.createElement('div');
    div.className = 'system-notification';
    div.innerText = '⚙️ ' + text;
    container.appendChild(div);
    window.scrollTo(0, document.body.scrollHeight);
};

window.showStatus = function(text) {
    const container = document.getElementById('chat-container');
    let statusDiv = document.getElementById('active-status');
    if (!statusDiv) {
        statusDiv = document.createElement('div');
        statusDiv.id = 'active-status';
        statusDiv.className = 'status-badge';
        container.appendChild(statusDiv);
    }
    statusDiv.innerText = text;
    window.scrollTo(0, document.body.scrollHeight);
};

function clearStatus() {
    const statusDiv = document.getElementById('active-status');
    if (statusDiv) statusDiv.remove();
}

function startAssistantMessage(preserveWorkerRaw = false) {
    clearStatus();
    const container = document.getElementById('chat-container');
    currentAssistantDiv = document.createElement('div');
    currentAssistantDiv.className = 'message assistant';
    // Start collecting a new streamed response.
    currentAssistantRawText = '';
    if (!preserveWorkerRaw) {
        currentWorkerRawText = null;
    }
    container.appendChild(currentAssistantDiv);
}

// Called directly by Python when a new prepare step starts
window.startNewAssistantBox = function() {
    clearStatus();
    const container = document.getElementById('chat-container');
    currentAssistantDiv = document.createElement('div');
    currentAssistantDiv.className = 'message assistant';
    // Each prepared workflow step has independent response buffers.
    currentAssistantRawText = '';
    currentWorkerRawText = null;
    container.appendChild(currentAssistantDiv);
    window.scrollTo(0, document.body.scrollHeight);
};

window.appendChunk = function(text) {
    if (!currentAssistantDiv) {
        startAssistantMessage();
    }
    // Preserve the complete streamed response.
    currentAssistantRawText += text;
    // Existing visible streaming behavior.
    currentAssistantDiv.innerText += text;
};

window.setWorkerRawResponse = function(text) {
    // Store the independent Python worker snapshot.
    currentWorkerRawText = String(text ?? '');
};

window.finalizeAssistantMessage = function(fullText) {
    clearStatus();

    if (!currentAssistantDiv) {
        // Preserve the worker snapshot if no streamed message
        // was created before finalization.
        startAssistantMessage(true);
    }

    // ==========================================
    // 1. Collect all available response versions
    // ==========================================
    const finalText = String(fullText ?? '');
    const streamedText = currentAssistantRawText;
    const workerText = currentWorkerRawText;
    const rawSources = [];

    // Worker-level snapshot.
    if (workerText !== null && workerText.length > 0) {
        rawSources.push({
            label: 'Worker-captured stream (consultant.engine on_chunk)',
            text: workerText
        });
    }

    // GUI-level stream.
    // Include separately only if it differs from worker output.
    if (
        streamedText &&
        (workerText === null || streamedText !== workerText)
    ) {                        rawSources.push({
            label: 'GUI-captured stream',
            text: streamedText
        });
    }

    // Final assistant content stored in state.messages.
    // Include it only if it differs from the available streams.
    if (
        finalText &&
        finalText !== workerText &&
        finalText !== streamedText
    ) {
        rawSources.push({
            label: 'Final assistant content (state.messages)',
            text: finalText
        });
    }

    // Fallback.
    if (rawSources.length === 0) {
        rawSources.push({
            label: 'Final response',
            text: finalText
        });
    }

    // ==========================================
    // 2. Normal visible response rendering
    // ==========================================
    // Keep existing filtering behavior unchanged.
    let cleanedText = finalText.replace(
        /<tool_call>[\s\S]*?<\/tool_call>/g,
        ''
    ).trim();

    if (!cleanedText) {
        cleanedText = finalText;
    }

    let parsedHtml = '';

    if (typeof marked !== 'undefined') {
        parsedHtml = marked.parse(cleanedText);
    } else {
        parsedHtml =
            '<pre><code>' +
            cleanedText
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;") +
            '</code></pre>';
    }

    currentAssistantDiv.innerHTML = parsedHtml;

    // ==========================================
    // 3. Existing code block processing
    // ==========================================
    currentAssistantDiv.querySelectorAll('pre').forEach(pre => {
        if (!pre.parentNode.classList.contains('code-wrapper')) {
            const code = pre.querySelector('code');

            let lang = 'CODE';
            if (code) {
                const classList = Array.from(code.classList);
                const langClass = classList.find(
                    c => c.startsWith('language-')
                );
                if (langClass) {
                    lang = langClass
                        .replace('language-', '')
                        .toUpperCase();
                }
            }

            const wrapper = document.createElement('div');
            wrapper.className = 'code-wrapper';

            const header = document.createElement('div');
            header.className = 'code-header';

            const titleSpan = document.createElement('span');
            titleSpan.className = 'code-lang';
            titleSpan.innerText = lang;

            header.appendChild(titleSpan);

            const btn = document.createElement('button');
            btn.className = 'copy-btn';
            btn.innerText = 'Copy';

            btn.onclick = () => {
                const textToCopy = code
                    ? code.innerText
                    : pre.innerText;

                const textarea = document.createElement('textarea');

                textarea.value = textToCopy;
                textarea.style.position = 'fixed';
                textarea.style.opacity = '0';

                document.body.appendChild(textarea);

                textarea.focus();
                textarea.select();

                try {
                    const successful = document.execCommand('copy');
                    btn.innerText = successful ? 'Copied!' : 'Failed';
                } catch (err) {
                    btn.innerText = 'Error';
                }

                document.body.removeChild(textarea);

                setTimeout(() => btn.innerText = 'Copy', 2000);
            };

            header.appendChild(btn);
            pre.parentNode.insertBefore(wrapper, pre);

            wrapper.appendChild(header);
            wrapper.appendChild(pre);
        }
    });


    if (typeof hljs !== 'undefined') {
        currentAssistantDiv.querySelectorAll('pre code').forEach(block => {
            hljs.highlightElement(block);
        });
    }

    // ==========================================
    // 4. Raw Response Inspector
    // ==========================================
    const details = document.createElement('details');
    details.className = 'raw-response-details';

    // No "open" attribute.
    // The inspector is therefore collapsed by default.

    const summary = document.createElement('summary');

    summary.textContent =
        '🔍 Inspect raw response (hidden content, tags, tool calls, etc.)';

    details.appendChild(summary);

    rawSources.forEach(source => {
        const sourceContainer = document.createElement('div');
        sourceContainer.className = 'raw-response-source';

        const label = document.createElement('div');
        label.className = 'raw-response-source-label';
        label.textContent = source.label;
        const rawPre = document.createElement('pre');
        rawPre.className = 'raw-response-content';

        // IMPORTANT:
        // Display raw content as literal text.
        // Never interpret the response as HTML.
        rawPre.textContent = source.text;

        sourceContainer.appendChild(label);
        sourceContainer.appendChild(rawPre);
        details.appendChild(sourceContainer);
    });

    currentAssistantDiv.insertBefore(details, currentAssistantDiv.firstChild);

    // ==========================================
    // 5. Reset buffers for the next response
    // ==========================================
    currentAssistantDiv = null;
    currentAssistantRawText = '';
    currentWorkerRawText = null;
    window.scrollTo(0, document.body.scrollHeight);
};
