/** The Learn section's outline. Topics without a page in learn/topics are listed but not linked yet. */
export interface Topic { slug: string; title: string; es: string; lab?: string }
export interface Block { title: string; es: string; topics: Topic[] }

export const SYLLABUS: Block[] = [
  { title: 'Foundations', es: 'Fundamentos', topics: [
    { slug: 'what-a-model-learns', title: 'What a model learns', es: 'Qué aprende un modelo' },
    { slug: 'data', title: 'Data, features and labels', es: 'Datos, variables y etiquetas', lab: 'data' },
    { slug: 'splits', title: 'Training, validation and test sets', es: 'Entrenamiento, validación y prueba' },
    { slug: 'overfitting', title: 'Overfitting and underfitting', es: 'Sobreajuste y subajuste' },
  ] },
  { title: 'Regression and gradient descent', es: 'Regresión y descenso de gradiente', topics: [
    { slug: 'linear-regression', title: 'Linear regression', es: 'Regresión lineal', lab: 'experiment/classic' },
    { slug: 'loss-functions', title: 'Loss functions', es: 'Funciones de pérdida' },
    { slug: 'gradient-descent', title: 'Gradient descent', es: 'Descenso de gradiente', lab: 'experiment/classic' },
    { slug: 'logistic-regression', title: 'Logistic regression', es: 'Regresión logística', lab: 'experiment/classic' },
  ] },
  { title: 'Classic models', es: 'Modelos clásicos', topics: [
    { slug: 'knn', title: 'k-nearest neighbors', es: 'k vecinos más cercanos', lab: 'experiment/classic' },
    { slug: 'decision-trees', title: 'Decision trees', es: 'Árboles de decisión', lab: 'experiment/classic' },
    { slug: 'ensembles', title: 'Random forests and boosting', es: 'Random forest y boosting', lab: 'experiment/classic' },
    { slug: 'svm', title: 'Support vector machines', es: 'Máquinas de soporte vectorial', lab: 'experiment/classic' },
    { slug: 'naive-bayes', title: 'Naive Bayes', es: 'Naive Bayes', lab: 'experiment/classic' },
    { slug: 'clustering', title: 'k-means and DBSCAN', es: 'k-means y DBSCAN', lab: 'experiment/classic' },
    { slug: 'projections', title: 'PCA, t-SNE and UMAP', es: 'PCA, t-SNE y UMAP', lab: 'experiment/classic' },
  ] },
  { title: 'Evaluation', es: 'Evaluación', topics: [
    { slug: 'classification-metrics', title: 'Accuracy, precision and recall', es: 'Exactitud, precisión y exhaustividad' },
    { slug: 'confusion-matrix', title: 'The confusion matrix', es: 'La matriz de confusión' },
    { slug: 'roc-pr', title: 'ROC and precision-recall curves', es: 'Curvas ROC y de precisión-exhaustividad' },
    { slug: 'regression-metrics', title: 'Regression metrics', es: 'Métricas de regresión' },
    { slug: 'cross-validation', title: 'Cross-validation', es: 'Validación cruzada' },
    { slug: 'bias-variance', title: 'Bias and variance', es: 'Sesgo y varianza' },
  ] },
  { title: 'Neural networks', es: 'Redes neuronales', topics: [
    { slug: 'neuron', title: 'The neuron', es: 'La neurona', lab: 'play/2d' },
    { slug: 'activations', title: 'Activation functions', es: 'Funciones de activación', lab: 'play/2d' },
    { slug: 'layers', title: 'Layers and depth', es: 'Capas y profundidad', lab: 'experiment/nets' },
    { slug: 'backpropagation', title: 'Backpropagation', es: 'Retropropagación' },
    { slug: 'optimizers', title: 'SGD, momentum and Adam', es: 'SGD, momentum y Adam', lab: 'experiment/nets' },
    { slug: 'regularization', title: 'Weight decay and dropout', es: 'Weight decay y dropout', lab: 'experiment/nets' },
    { slug: 'batchnorm', title: 'Batch normalization', es: 'Normalización por lotes', lab: 'experiment/nets' },
    { slug: 'vanishing-gradients', title: 'Initialization and vanishing gradients', es: 'Inicialización y gradientes que se desvanecen', lab: 'experiment/nets' },
  ] },
  { title: 'Convolutional networks', es: 'Redes convolucionales', topics: [
    { slug: 'convolution', title: 'Convolution', es: 'Convolución', lab: 'experiment/nets' },
    { slug: 'pooling', title: 'Pooling and receptive fields', es: 'Pooling y campo receptivo', lab: 'experiment/nets' },
    { slug: 'residual', title: 'Residual connections', es: 'Conexiones residuales', lab: 'experiment/nets' },
    { slug: 'saliency', title: 'What a CNN looks at', es: 'Qué mira una CNN', lab: 'play/draw' },
  ] },
  { title: 'Sequences and transformers', es: 'Secuencias y transformers', topics: [
    { slug: 'rnn', title: 'Recurrent networks', es: 'Redes recurrentes', lab: 'experiment/seq' },
    { slug: 'lstm-gru', title: 'LSTM and GRU', es: 'LSTM y GRU', lab: 'experiment/seq' },
    { slug: 'embeddings', title: 'Embeddings', es: 'Embeddings', lab: 'experiment/seq' },
    { slug: 'attention', title: 'Attention', es: 'Atención', lab: 'experiment/seq' },
    { slug: 'transformers', title: 'Transformers', es: 'Transformers', lab: 'experiment/seq' },
    { slug: 'sampling', title: 'Temperature and top-k sampling', es: 'Temperatura y muestreo top-k', lab: 'experiment/seq' },
  ] },
  { title: 'Generative models', es: 'Modelos generativos', topics: [
    { slug: 'autoencoders', title: 'Autoencoders', es: 'Autoencoders', lab: 'play/latent' },
    { slug: 'vae', title: 'Variational autoencoders', es: 'Autoencoders variacionales', lab: 'play/latent' },
  ] },
  { title: 'Reinforcement learning', es: 'Aprendizaje por refuerzo', topics: [
    { slug: 'rl-basics', title: 'Agents, rewards and episodes', es: 'Agentes, recompensas y episodios', lab: 'play/games' },
    { slug: 'dqn', title: 'Q-learning and DQN', es: 'Q-learning y DQN', lab: 'play/games' },
    { slug: 'ppo', title: 'Policy gradients and PPO', es: 'Gradientes de política y PPO', lab: 'play/games' },
    { slug: 'neuroevolution', title: 'Neuroevolution', es: 'Neuroevolución', lab: 'play/games' },
  ] },
  { title: 'In practice', es: 'En la práctica', topics: [
    { slug: 'hyperparameter-search', title: 'Hyperparameter search', es: 'Búsqueda de hiperparámetros', lab: 'experiment/nets' },
    { slug: 'schedules', title: 'Learning rate schedules and early stopping', es: 'Calendarios de learning rate y parada temprana', lab: 'experiment/nets' },
    { slug: 'gpu-memory', title: 'What fits on a GPU', es: 'Qué cabe en una GPU' },
    { slug: 'export', title: 'Using a trained model elsewhere', es: 'Usar un modelo entrenado en otro lado' },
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
