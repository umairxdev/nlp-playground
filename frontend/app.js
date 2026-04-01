// Tab navigation
document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    });
});

// Helpers
function show(el) { el.classList.remove("hidden"); }
function hide(el) { el.classList.add("hidden"); }

async function apiPost(url, body) {
    const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    if (!res.ok) {
        const err = await res.text();
        throw new Error(err || "Request failed");
    }
    return res.json();
}

function showError(id, msg) {
    const el = document.getElementById(id);
    el.textContent = msg;
    show(el);
}

// Load corpus info
async function loadCorpusInfo() {
    try {
        const res = await fetch("/api/corpus-info");
        const data = await res.json();
        document.getElementById("info-words").textContent = data.total_words.toLocaleString();
        document.getElementById("info-vocab").textContent = data.vocabulary_size.toLocaleString();
        document.getElementById("info-bigrams").textContent = data.unique_bigrams.toLocaleString();
    } catch (e) {
        console.error("Failed to load corpus info:", e);
    }
}

// ---- Spell Correct ----
document.getElementById("correct-btn").addEventListener("click", async () => {
    const sentence = document.getElementById("correct-input").value.trim();
    if (!sentence) return;

    const result = document.getElementById("correct-result");
    const spinner = document.getElementById("correct-spinner");
    const error = document.getElementById("correct-error");
    hide(result); hide(error); show(spinner);

    try {
        const data = await apiPost("/api/correct", { sentence });

        document.getElementById("correct-original").innerHTML =
            "<strong>Original:</strong> " + data.original;

        let correctedHtml = "<strong>Corrected:</strong> ";
        data.changes.forEach((c) => {
            if (c.changed) {
                correctedHtml += '<span class="word-changed">' + c.corrected + "</span> ";
            } else {
                correctedHtml += '<span class="word-ok">' + c.corrected + "</span> ";
            }
        });
        document.getElementById("correct-output").innerHTML = correctedHtml;

        let changesHtml = "";
        data.changes.forEach((c) => {
            if (c.changed) {
                changesHtml += '<span class="change-item changed">' + c.original + " &rarr; " + c.corrected + "</span>";
            } else {
                changesHtml += '<span class="change-item unchanged">' + c.original + " &check;</span>";
            }
        });
        document.getElementById("correct-changes").innerHTML = changesHtml;

        show(result);
    } catch (e) {
        showError("correct-error", "Error: " + e.message);
    } finally {
        hide(spinner);
    }
});

// ---- Complete Sentence ----
document.getElementById("complete-btn").addEventListener("click", async () => {
    const sentence = document.getElementById("complete-input").value.trim();
    const maxWords = parseInt(document.getElementById("max-words").value) || 5;
    if (!sentence) return;

    const result = document.getElementById("complete-result");
    const spinner = document.getElementById("complete-spinner");
    const error = document.getElementById("complete-error");
    hide(result); hide(error); show(spinner);

    try {
        const data = await apiPost("/api/complete", { sentence, max_words: maxWords });

        document.getElementById("complete-corrected").innerHTML =
            "<strong>After spell correction:</strong> " + data.corrected;
        document.getElementById("complete-output").innerHTML =
            "<strong>Completed:</strong> " + data.completed;

        // Bar chart
        const chart = document.getElementById("complete-chart");
        chart.innerHTML = "";
        if (data.top_next_words.length === 0) {
            chart.innerHTML = '<p style="color: var(--text-muted);">No predictions available for the last word.</p>';
        } else {
            const maxProb = Math.max(...data.top_next_words.map((w) => w.probability));
            data.top_next_words.forEach((w) => {
                const pct = maxProb > 0 ? (w.probability / maxProb) * 100 : 0;
                chart.innerHTML +=
                    '<div class="bar-row">' +
                    '  <span class="bar-label">' + w.word + "</span>" +
                    '  <div class="bar-track">' +
                    '    <div class="bar-fill" style="width:' + pct + '%">' + (w.probability * 100).toFixed(1) + "%</div>" +
                    "  </div>" +
                    "</div>";
            });
        }

        show(result);
    } catch (e) {
        showError("complete-error", "Error: " + e.message);
    } finally {
        hide(spinner);
    }
});

// ---- N-gram Analysis ----
document.getElementById("ngrams-btn").addEventListener("click", async () => {
    const sentence = document.getElementById("ngrams-input").value.trim();
    if (!sentence) return;

    const result = document.getElementById("ngrams-result");
    const spinner = document.getElementById("ngrams-spinner");
    const error = document.getElementById("ngrams-error");
    hide(result); hide(error); show(spinner);

    try {
        const data = await apiPost("/api/ngrams", { sentence });

        // Table
        const tbody = document.querySelector("#ngrams-table tbody");
        tbody.innerHTML = "";
        data.bigrams.forEach((b) => {
            tbody.innerHTML +=
                "<tr>" +
                "<td>" + b.bigram + "</td>" +
                "<td>" + b.count + "</td>" +
                "<td>" + b.mle.toFixed(6) + "</td>" +
                "<td>" + b.laplace.toFixed(6) + "</td>" +
                "<td>" + b.add_k.toFixed(6) + "</td>" +
                "<td>" + b.backoff.toFixed(6) + "</td>" +
                "</tr>";
        });

        // Perplexity cards
        const cards = document.getElementById("perplexity-cards");
        const methods = [
            { key: "mle", label: "MLE", cls: "mle" },
            { key: "laplace", label: "Laplace", cls: "laplace" },
            { key: "add_k", label: "Add-k", cls: "add-k" },
            { key: "backoff", label: "Backoff", cls: "backoff" },
        ];
        cards.innerHTML = "";
        methods.forEach((m) => {
            const val = data.perplexity[m.key];
            const display = val === Infinity || val === null ? "&infin;" : val.toFixed(2);
            cards.innerHTML +=
                '<div class="stat-card ' + m.cls + '">' +
                '  <div class="label">' + m.label + "</div>" +
                '  <div class="value">' + display + "</div>" +
                "</div>";
        });

        show(result);
    } catch (e) {
        showError("ngrams-error", "Error: " + e.message);
    } finally {
        hide(spinner);
    }
});

// ---- Upload Corpus ----
document.getElementById("corpus-file").addEventListener("change", (e) => {
    const name = e.target.files.length > 0 ? e.target.files[0].name : "No file selected";
    document.getElementById("file-name").textContent = name;
});

document.getElementById("upload-btn").addEventListener("click", async () => {
    const fileInput = document.getElementById("corpus-file");
    if (!fileInput.files.length) {
        showError("upload-error", "Please select a .txt file first.");
        return;
    }

    const result = document.getElementById("upload-result");
    const spinner = document.getElementById("upload-spinner");
    const error = document.getElementById("upload-error");
    hide(result); hide(error); show(spinner);

    try {
        const formData = new FormData();
        formData.append("file", fileInput.files[0]);

        const res = await fetch("/api/upload-corpus", { method: "POST", body: formData });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();

        document.getElementById("upload-message").textContent = data.message;

        document.getElementById("upload-stats").innerHTML =
            '<div class="stat-card laplace"><div class="label">Total Words</div><div class="value">' + data.total_words.toLocaleString() + "</div></div>" +
            '<div class="stat-card add-k"><div class="label">Vocabulary</div><div class="value">' + data.vocabulary_size.toLocaleString() + "</div></div>" +
            '<div class="stat-card backoff"><div class="label">Unique Bigrams</div><div class="value">' + data.unique_bigrams.toLocaleString() + "</div></div>";

        show(result);
        loadCorpusInfo();
    } catch (e) {
        showError("upload-error", "Error: " + e.message);
    } finally {
        hide(spinner);
    }
});

// Init
loadCorpusInfo();
