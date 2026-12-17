import type { KeyboardEvent } from 'react'

/** Spread on a non-button element that already has an onClick (a list row, a bar, a header cell) so it works like a
 * button: it takes focus with Tab, and Enter or Space clicks it. Use a real <button> when the markup allows it; this is
 * for rows whose layout would break inside one. Mark the selected row with aria-current next to it.
 *
 * On a run row whose comparison checkbox must not sit inside a button, put it on the row's name instead: the click
 * bubbles up to the row's own onClick. */
export const asButton = {
  role: 'button' as const,
  tabIndex: 0,
  onKeyDown: (e: KeyboardEvent<HTMLElement>) => {
    // Only keys pressed on this element: Space on a checkbox inside it must still tick the checkbox.
    if (e.target !== e.currentTarget) return
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      e.currentTarget.click()
    }
  },
}
