// =============================================================================
// FILE     : static/index.js
// PURPOSE  : JavaScript for the Home Page — controls the card carousel and
//            the dark/light theme toggle.
//
// KEY CONCEPTS USED:
//   - DOM Manipulation : Selecting and modifying HTML elements via JavaScript
//   - Event Listeners  : Responding to user clicks (buttons)
//   - Modular Arithmetic (%) : Used to create a circular/infinite carousel
//   - localStorage     : Saves the user's theme preference in the browser
//                        so the dark/light choice persists across page visits
// =============================================================================

// Wait until the entire HTML page has finished loading before running any code.
// This prevents errors from trying to access elements that don't exist yet.
document.addEventListener('DOMContentLoaded', function () {

    // ── Element References ────────────────────────────────────────────────────
    // Select all interactive elements from the DOM
    const themeToggle   = document.getElementById('theme-toggle'); // Dark/Light button
    const body          = document.body;
    const cards         = document.querySelectorAll('.card');       // All 3 detection cards
    const prevButton    = document.getElementById('prev-card');     // ← Previous button
    const nextButton    = document.getElementById('next-card');     // → Next button
    const numberOfCards = cards.length;                            // Always 3

    // Track which card is currently in the centre (index 0 = first card active)
    let currentIndex = 0;


    // =========================================================================
    // FUNCTION: updateCardIndices()
    // PURPOSE : Recalculates and sets the data-index attribute on every card.
    //           CSS uses data-index to determine position (centre, left, right).
    //
    // HOW IT WORKS — Example with 3 cards (A, B, C):
    //   If currentIndex = 0 → A=centre(0), B=right(1), C=left(2)
    //   If currentIndex = 1 → B=centre(0), C=right(1), A=left(2)
    //   The modulo (%) ensures wrapping: (2 - 1 + 3) % 3 = 1  etc.
    // =========================================================================
    function updateCardIndices() {
        cards.forEach((card, index) => {
            // Calculate new visual position using circular offset
            const newIndex = (index - currentIndex + numberOfCards) % numberOfCards;
            card.dataset.index = newIndex;  // CSS [data-index="0"] selects active card
        });
    }

    // Set initial card positions when the page first loads
    updateCardIndices();


    // ─── NEXT BUTTON ──────────────────────────────────────────────────────────
    // Clicking "Next" moves the carousel so the NEXT card comes to the centre.
    // Decrementing currentIndex (with wrap-around) achieves the right-to-left scroll.
    nextButton.addEventListener('click', () => {
        currentIndex = (currentIndex - 1 + numberOfCards) % numberOfCards;
        updateCardIndices();
    });


    // ─── PREVIOUS BUTTON ──────────────────────────────────────────────────────
    // Clicking "Previous" moves the carousel so the PREVIOUS card comes to centre.
    prevButton.addEventListener('click', () => {
        currentIndex = (currentIndex + 1) % numberOfCards;
        updateCardIndices();
    });


    // =========================================================================
    // THEME TOGGLE
    // Adds/removes the 'light-theme' class from <body>.
    // CSS then overrides colours based on whether this class is present.
    // localStorage persists the preference so the correct theme loads on return.
    // =========================================================================
    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            body.classList.toggle('light-theme'); // Switch between dark/light
            const isLightTheme = body.classList.contains('light-theme');
            // Save choice: 'light' or 'dark' in browser's local storage
            localStorage.setItem('theme', isLightTheme ? 'light' : 'dark');
        });

        // On page load: restore the previously saved theme preference
        const savedTheme = localStorage.getItem('theme');
        if (savedTheme === 'light') {
            body.classList.add('light-theme');
        }
    }

}); // End DOMContentLoaded