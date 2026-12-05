const queryInput = document.querySelector("#case-query");
const categorySelect = document.querySelector("#case-category");
const resetButton = document.querySelector("#case-reset");
const table = document.querySelector("#case-table");

function revealRoute() {
    const target = document.getElementById(window.location.hash.slice(1));
    if (target instanceof HTMLDetailsElement) target.open = true;
}

window.addEventListener("hashchange", revealRoute);
revealRoute();

if (table && queryInput && categorySelect && resetButton) {
    const rows = Array.from(table.tBodies[0].rows);
    const status = document.querySelector("#case-status");

    function filterCases() {
        const terms = queryInput.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
        const category = categorySelect.value;
        let matches = 0;
        for (const row of rows) {
            const text = row.textContent.toLowerCase();
            const visible = (!category || row.dataset.category === category)
                && terms.every(term => text.includes(term));
            row.hidden = !visible;
            if (visible) matches++;
        }
        status.textContent = matches
            ? `${matches} of ${rows.length} cases`
            : "No cases match. Change the search or strategy.";
    }

    queryInput.addEventListener("input", filterCases);
    categorySelect.addEventListener("change", filterCases);
    resetButton.addEventListener("click", () => {
        queryInput.value = "";
        categorySelect.value = "";
        filterCases();
        queryInput.focus();
    });
    for (const link of document.querySelectorAll('.route a[href^="#case-"]')) {
        link.addEventListener("click", () => {
            queryInput.value = "";
            categorySelect.value = "";
            filterCases();
        });
    }
    document.querySelector(".filters").hidden = false;
}
