// MathML elements in JSX. Browsers render MathML natively, so equations need no library; React creates these
// in the MathML namespace when they sit inside <math>.
import type { ReactNode } from 'react'

type M = {
  children?: ReactNode
  className?: string
  display?: 'block' | 'inline'
  mathvariant?: string
  stretchy?: string
  form?: string
  lspace?: string
  rspace?: string
  width?: string
}

declare module 'react' {
  namespace JSX {
    interface IntrinsicElements {
      math: M; mrow: M; mi: M; mn: M; mo: M; mfrac: M; msub: M; msup: M; msubsup: M
      munderover: M; munder: M; mover: M; mtext: M; msqrt: M; mspace: M; mstyle: M
    }
  }
}
