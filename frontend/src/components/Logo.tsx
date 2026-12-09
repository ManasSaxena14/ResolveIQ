/**
 * The ResolveIQ mark: a square whose top-right quarter has stepped out of it. Three
 * quarters stay as one solid block in ink; the lifted quarter is the stamp color. It
 * stands for the one ticket that needs attention, picked out of the pile.
 *
 * Drawn on a 36-unit grid in steps of 4. The colors follow the theme, so the mark needs
 * no background tile.
 */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 36 36" aria-hidden="true">
      <path className="logo-base" d="M0 4H16V20H32V36H0Z" />
      <rect className="logo-piece" x="20" y="0" width="16" height="16" />
    </svg>
  )
}
