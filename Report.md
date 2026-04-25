## Experiment Report

---
### Introduction
This project implements a three-layer neural network classifier for Fashion-MNIST using NumPy only. The experiment contains the following parts: 

1. **Model definition** : This model is a three-layer neural network with linear layers. The default settings are: 

| Item | Setting |
| --- | --- |
| Input layer | 784 neurons |
| Hidden layer 1 | 256 neurons |
| Hidden layer 2 | 128 neurons |
| Output layer | 10 neurons |
| Activation function | ReLU (alternative to sigmoid, tanh) |
| Regularization | L2 (default: 0.01) |
| Loss function | Cross-Entropy Loss |
| Optimizer | SGD |
| Learning rate | 0.05 |
| Learning rate decay | 0.95 |
| Batch size | 128 |
| Epochs | 20 |

2. **Dataset preparation** : 

- **Split** : The dataset is downloaded from the official Fashion-MNIST website. The training set is split into training and validation sets with a 90% split. The test set is used for evaluation.
- **Preprocessing** : The $28 \times 28$ images are reshape to $784$ neurons as the input to the model. Meanwhile, the images are normalized to range $[0, 1]$ and have a zero mean and unit variance.

3. **Experiment Result** : The loss curve and accuracy in validation curve are shown below. 

![Loss Curve](report_assets/loss_curves.png) ![Accuracy Curve](report_assets/val_accuracy_curve.png)

It is obviously that the model achieves a validation accuracy of around 89% after 12 epochs. The validation loss and the validation accuracy meet their minimum (or maximum) at around epoch 12, which means the model has converged and overfitting has occurred.

---
### Weights visualization
The weights of the first layer (input to hidden layer 1) are visualized as 28x28 images. Each image corresponds to one neuron in the hidden layer. Some of the visualization images are shown below:

![First-Layer Hidden Weights](report_assets/first_layer_weights.png)

From the figure, the learned first-layer patterns are not as clean as hand-crafted edge detectors or convolutional filters. Most neurons show relatively diffuse red-blue patches spread over the whole image, which means this MLP mainly learns coarse global templates in pixel space rather than highly localized visual primitives.

Still, several useful spatial tendencies can be observed:

- Some units, such as Unit 67, Unit 54, and Unit 141, show relatively clear vertical structures near the center of the image. These patterns may respond to the vertical body axis of clothes, coat openings, or the elongated contour of dresses and upper garments.
- A few neurons place stronger responses in the center region than near the boundary, suggesting that the network has learned that the main clothing mass is usually concentrated around the middle of the canvas rather than at the corners.
- Some units have stronger contrast in the lower half of the image, which can help distinguish footwear classes from upper-body clothing, since shoes tend to occupy lower image positions in Fashion-MNIST.
- The lack of very sharp local structures also explains why the model still confuses visually similar categories such as Shirt and T-shirt/top or Coat and Pullover: the fully connected MLP captures global silhouette cues better than fine local details like collar shape, sleeve boundary, or opening structure.

Overall, the first hidden layer has learned weak edge-like responses, rough vertical contours, and class-dependent spatial distribution patterns, but these features remain broad and noisy because the model directly processes flattened pixels instead of using local convolutional receptive fields.

---
### Error analysis

The confusion matrix heatmap on the test set is shown below:

![Confusion Matrix Heatmap](report_assets/confusion_matrix_heatmap.png)

From the heatmap, the clearest off-diagonal confusion appears among visually similar upper-body classes, especially T-shirt/top and Shirt, Pullover and Coat, as well as Coat and Shirt. This pattern is expected because the current model is a fully connected MLP operating on flattened pixels, so it learns global silhouettes more easily than fine local structures.

Several representative misclassified test images are shown below:

![Representative Misclassified Samples](report_assets/misclassified_samples.png)

Possible reasons for these mistakes are:

- **Sample index 27: true label = T-shirt/top, predicted label = Shirt.** 
  Both classes are upper-body garments with similar global silhouettes, so the MLP relies on coarse outline cues and misses finer evidence such as collar and sleeve structure.
- **Sample index 222: true label = Pullover, predicted label = Coat.**
  Both are long-sleeved upper garments, but their difference depends more on opening structure and thickness, which a fully connected model does not capture well.
- **Sample index 49: true label = Pullover, predicted label = Shirt.**
   The true and predicted classes share a similar global contour or spatial distribution, while the current MLP is still weak at modeling fine local details.
- **Sample index 135: true label = Shirt, predicted label = Coat.**
  This sample has a relatively long vertical silhouette, which makes it look coat-like at a global level even though the local garment details are weaker.
- **Sample index 40: true label = Shirt, predicted label = T-shirt/top.**
  Shirts and T-shirt/tops can look very similar in grayscale. When the collar, placket, or cuff details are weak, the model tends to choose the simpler class.
- **Sample index 57: true label = Coat, predicted label = Shirt.**
  After flattening, both garments produce strong central-body responses, and the model struggles to isolate coat length and opening details from the overall shape.

Overall, the model tends to misclassify classes that share similar coarse outlines or occupy similar spatial regions in the image. The errors suggest that the learned representation is strong enough to model global shape, but still weak in capturing fine-grained local cues.
