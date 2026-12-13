import type { ComponentType } from 'react'
import { DataFeatures } from './DataFeatures'
import { GradientDescent } from './GradientDescent'
import { Overfitting } from './Overfitting'
import { Splits } from './Splits'
import { WhatAModelLearns } from './WhatAModelLearns'

/** Written topics, by slug. A topic listed in the syllabus but missing here shows as "not written yet". */
export const TOPICS: Record<string, ComponentType> = {
  'what-a-model-learns': WhatAModelLearns,
  data: DataFeatures,
  splits: Splits,
  overfitting: Overfitting,
  'gradient-descent': GradientDescent,
}
