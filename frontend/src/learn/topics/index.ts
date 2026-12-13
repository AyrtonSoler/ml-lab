import type { ComponentType } from 'react'
import { Neuron } from './Neuron'
import { Layers } from './Layers'
import { Activations } from './Activations'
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
import { Backpropagation } from './Backpropagation'
import { Optimizers } from './Optimizers'
import { Regularization } from './Regularization'
import { BatchNorm } from './BatchNorm'
import { VanishingGradients } from './VanishingGradients'
import { Convolution } from './Convolution'
import { Pooling } from './Pooling'
import { Residual } from './Residual'
import { Saliency } from './Saliency'
import { Rnn } from './Rnn'
import { LstmGru } from './LstmGru'
import { Embeddings } from './Embeddings'
import { Attention } from './Attention'
import { Transformers } from './Transformers'
import { Sampling } from './Sampling'
import { Autoencoders } from './Autoencoders'
import { Vae } from './Vae'
import { RlBasics } from './RlBasics'
import { Dqn } from './Dqn'
import { Ppo } from './Ppo'
import { Neuroevolution } from './Neuroevolution'
import { HyperSearch } from './HyperSearch'
import { Schedules } from './Schedules'
import { GpuMemory } from './GpuMemory'
import { Export } from './Export'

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
  neuron: Neuron,
  activations: Activations,
  layers: Layers,
  backpropagation: Backpropagation,
  optimizers: Optimizers,
  regularization: Regularization,
  batchnorm: BatchNorm,
  'vanishing-gradients': VanishingGradients,
  convolution: Convolution,
  pooling: Pooling,
  residual: Residual,
  saliency: Saliency,
  rnn: Rnn,
  'lstm-gru': LstmGru,
  embeddings: Embeddings,
  attention: Attention,
  transformers: Transformers,
  sampling: Sampling,
  autoencoders: Autoencoders,
  vae: Vae,
  'rl-basics': RlBasics,
  'dqn': Dqn,
  'ppo': Ppo,
  'neuroevolution': Neuroevolution,
  'hyperparameter-search': HyperSearch,
  schedules: Schedules,
  'gpu-memory': GpuMemory,
  export: Export,
}
