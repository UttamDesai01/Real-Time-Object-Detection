// =============================================================================
// FILE     : static/result.js
// PURPOSE  : JavaScript for the Detection Result Pages (result.html / result2.html)
//
// FEATURES:
//   1. Show/Hide Detection Details panel (toggle button)
//   2. Dark / Light theme toggle with localStorage persistence
//
// KEY CONCEPTS:
//   - Conditional DOM display : style.display = 'block' / 'none'
//   - Dynamic button labels   : Changing button text based on panel state
//   - localStorage            : Remembers theme choice between page visits
// =============================================================================

// Run after the full HTML page has loaded
document.addEventListener('DOMContentLoaded', function () {

    // ── Element References ────────────────────────────────────────────────────
    // The "Show Detection Details" toggle button (only exists on result pages)
    const showResultsButton         = document.getElementById('show-results-button');
    // The container div that holds the detection details text
    const detectionDetailsContainer = document.getElementById('detection-details-container');


    // =========================================================================
    // FEATURE 1: Detection Details Toggle
    // When the user clicks "Show Detection Details", the details panel slides
    // into view. Clicking again hides it. The button label updates accordingly.
    //
    // The panel starts hidden (display: '' which CSS defaults to 'none').
    // =========================================================================
    if (showResultsButton && detectionDetailsContainer) {
        showResultsButton.addEventListener('click', () => {
            const isHidden =
                detectionDetailsContainer.style.display === 'none' ||
                detectionDetailsContainer.style.display === '';

            if (isHidden) {
                // Show the panel
                detectionDetailsContainer.style.display = 'block';
                showResultsButton.textContent = 'Hide Detection Details'; // Update label
            } else {
                // Hide the panel
                detectionDetailsContainer.style.display = 'none';
                showResultsButton.textContent = 'Show Detection Details'; // Reset label
            }
        });
    }


    // =========================================================================
    // FEATURE 2: Dark / Light Theme Toggle
    // Same logic as index.js — adds/removes 'light-theme' class on <body>
    // and saves preference to localStorage so it persists across pages.
    // =========================================================================
    const themeToggle = document.getElementById('theme-toggle');
    const body        = document.body;

    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            body.classList.toggle('light-theme');
            const isLightTheme = body.classList.contains('light-theme');
            localStorage.setItem('theme', isLightTheme ? 'light' : 'dark');
        });

        // Restore saved theme on page load
        const savedTheme = localStorage.getItem('theme');
        if (savedTheme === 'light') {
            body.classList.add('light-theme');
        }
    }

}); // End DOMContentLoaded