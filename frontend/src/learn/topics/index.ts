import type { ComponentType } from 'react'
import { GradientDescent } from './GradientDescent'

/** Written topics, by slug. A topic listed in the syllabus but missing here shows as "not written yet". */
export const TOPICS: Record<string, ComponentType> = {
  'gradient-descent': GradientDescent,
}
