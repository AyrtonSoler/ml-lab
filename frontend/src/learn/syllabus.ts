/** The Learn section's outline. Topics without a page in learn/topics are listed but not linked yet. */
export interface Topic { slug: string; title: string; lab?: string }
export interface Block { title: string; topics: Topic[] }

export const SYLLABUS: Block[] = [
  { title: 'Foundations', topics: [
    { slug: 'what-a-model-learns', title: 'What a model learns' },
    { slug: 'data', title: 'Data, features and labels', lab: 'data' },
    { slug: 'splits', title: 'Training, validation and test sets' },
    { slug: 'overfitting', title: 'Overfitting and underfitting' },
  ] },
  { title: 'Regression and gradient descent', topics: [
    { slug: 'linear-regression', title: 'Linear regression', lab: 'experiment/classic' },
    { slug: 'loss-functions', title: 'Loss functions' },
    { slug: 'gradient-descent', title: 'Gradient descent', lab: 'experiment/classic' },
    { slug: 'logistic-regression', title: 'Logistic regression', lab: 'experiment/classic' },
  ] },
  { title: 'Classic models', topics: [
    { slug: 'knn', title: 'k-nearest neighbors', lab: 'experiment/classic' },
    { slug: 'decision-trees', title: 'Decision trees', lab: 'experiment/classic' },
    { slug: 'ensembles', title: 'Random forests and boosting', lab: 'experiment/classic' },
    { slug: 'svm', title: 'Support vector machines', lab: 'experiment/classic' },
    { slug: 'naive-bayes', title: 'Naive Bayes', lab: 'experiment/classic' },
    { slug: 'clustering', title: 'k-means and DBSCAN', lab: 'experiment/classic' },
    { slug: 'projections', title: 'PCA, t-SNE and UMAP', lab: 'experiment/classic' },
  ] },
  { title: 'Evaluation', topics: [
    { slug: 'classification-metrics', title: 'Accuracy, precision and recall' },
    { slug: 'confusion-matrix', title: 'The confusion matrix' },
    { slug: 'roc-pr', title: 'ROC and precision-recall curves' },
    { slug: 'regression-metrics', title: 'Regression metrics' },
    { slug: 'cross-validation', title: 'Cross-validation' },
    { slug: 'bias-variance', title: 'Bias and variance' },
  ] },
  { title: 'Neural networks', topics: [
    { slug: 'neuron', title: 'The neuron', lab: 'play/2d' },
    { slug: 'activations', title: 'Activation functions', lab: 'play/2d' },
    { slug: 'layers', title: 'Layers and depth', lab: 'experiment/nets' },
    { slug: 'backpropagation', title: 'Backpropagation' },
    { slug: 'optimizers', title: 'SGD, momentum and Adam', lab: 'experiment/nets' },
    { slug: 'regularization', title: 'Weight decay and dropout', lab: 'experiment/nets' },
    { slug: 'batchnorm', title: 'Batch normalization', lab: 'experiment/nets' },
    { slug: 'vanishing-gradients', title: 'Initialization and vanishing gradients', lab: 'experiment/nets' },
  ] },
  { title: 'Convolutional networks', topics: [
    { slug: 'convolution', title: 'Convolution', lab: 'experiment/nets' },
    { slug: 'pooling', title: 'Pooling and receptive fields', lab: 'experiment/nets' },
    { slug: 'residual', title: 'Residual connections', lab: 'experiment/nets' },
    { slug: 'saliency', title: 'What a CNN looks at', lab: 'play/draw' },
  ] },
  { title: 'Sequences and transformers', topics: [
    { slug: 'rnn', title: 'Recurrent networks', lab: 'experiment/seq' },
    { slug: 'lstm-gru', title: 'LSTM and GRU', lab: 'experiment/seq' },
    { slug: 'embeddings', title: 'Embeddings', lab: 'experiment/seq' },
    { slug: 'attention', title: 'Attention', lab: 'experiment/seq' },
    { slug: 'transformers', title: 'Transformers', lab: 'experiment/seq' },
    { slug: 'sampling', title: 'Temperature and top-k sampling', lab: 'experiment/seq' },
  ] },
  { title: 'Generative models', topics: [
    { slug: 'autoencoders', title: 'Autoencoders', lab: 'play/latent' },
    { slug: 'vae', title: 'Variational autoencoders', lab: 'play/latent' },
  ] },
  { title: 'Reinforcement learning', topics: [
    { slug: 'rl-basics', title: 'Agents, rewards and episodes', lab: 'play/games' },
    { slug: 'dqn', title: 'Q-learning and DQN', lab: 'play/games' },
    { slug: 'ppo', title: 'Policy gradients and PPO', lab: 'play/games' },
    { slug: 'neuroevolution', title: 'Neuroevolution', lab: 'play/games' },
  ] },
  { title: 'In practice', topics: [
    { slug: 'hyperparameter-search', title: 'Hyperparameter search', lab: 'experiment/nets' },
    { slug: 'schedules', title: 'Learning rate schedules and early stopping', lab: 'experiment/nets' },
    { slug: 'gpu-memory', title: 'What fits on a GPU' },
    { slug: 'export', title: 'Using a trained model elsewhere' },
  ] },
]

export const ALL_TOPICS = SYLLABUS.flatMap((b) => b.topics)

export const findTopic = (slug: string) => {
  for (const [bi, b] of SYLLABUS.entries()) {
    const ti = b.topics.findIndex((t) => t.slug === slug)
    if (ti >= 0) return { block: b, blockIndex: bi, topic: b.topics[ti], topicIndex: ti }
  }
  return null
}
