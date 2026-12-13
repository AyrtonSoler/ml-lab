import type { ComponentType } from 'react'
import { BiasVariance } from './BiasVariance'
import { ClassificationMetrics } from './ClassificationMetrics'
import { Clustering } from './Clustering'
import { ConfusionMatrix } from './ConfusionMatrix'
import { CrossValidation } from './CrossValidation'
import { DataFeatures } from './DataFeatures'
import { DecisionTrees } from './DecisionTrees'
import { Ensembles } from './Ensembles'
import { GradientDescent } from './GradientDescent'
import { Knn } from './Knn'
import { LinearRegression } from './LinearRegression'
import { LogisticRegression } from './LogisticRegression'
import { LossFunctions } from './LossFunctions'
import { NaiveBayes } from './NaiveBayes'
import { Overfitting } from './Overfitting'
import { Projections } from './Projections'
import { RegressionMetrics } from './RegressionMetrics'
import { RocPr } from './RocPr'
import { Splits } from './Splits'
import { Svm } from './Svm'
import { WhatAModelLearns } from './WhatAModelLearns'

/** Written topics, by slug. A topic listed in the syllabus but missing here shows as "not written yet". */
export const TOPICS: Record<string, ComponentType> = {
  'what-a-model-learns': WhatAModelLearns,
  data: DataFeatures,
  splits: Splits,
  overfitting: Overfitting,
  'linear-regression': LinearRegression,
  'loss-functions': LossFunctions,
  'gradient-descent': GradientDescent,
  'logistic-regression': LogisticRegression,
  knn: Knn,
  'decision-trees': DecisionTrees,
  ensembles: Ensembles,
  svm: Svm,
  'naive-bayes': NaiveBayes,
  clustering: Clustering,
  projections: Projections,
  'classification-metrics': ClassificationMetrics,
  'confusion-matrix': ConfusionMatrix,
  'roc-pr': RocPr,
  'regression-metrics': RegressionMetrics,
  'cross-validation': CrossValidation,
  'bias-variance': BiasVariance,
}
